import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  createDefaultParams,
  EXPRESSION_PRESETS,
  PARAM_DEFINITIONS,
  VOWEL_PRESETS,
  type DeformerTree,
  type Live2DPartMeta,
  type MotionClip,
  type MotionPlaybackState,
  type ParamGroupId,
  type ParamId,
  type ParamValues,
  type PhysicsConfig,
  type RenderOptions,
  type RigManifest,
  type RotationKeyform,
  type StudioMode,
} from './types/live2d';
import type {
  KimodoEngineState,
  KimodoGenerateMetrics,
  KimodoGenerateRequest,
  KimodoGenerateResponse,
  KimodoHealthResponse,
  KimodoMotionPayload,
  KimodoSavedMotionMeta,
} from './types/kimodo';
import { Live2DPhysicsEngine } from './engine/physics';
import { BUILTIN_MOTIONS, DEFAULT_COMBO_IDS, Live2DMotionPlayer } from './engine/motionPlayer';
import { parseMotion3Json } from './engine/motion3Parser';
import { parseArkitJson, parseAudio2FaceCsv } from './engine/arkitRetargeter';
import {
  parseBvh,
  parseKimodoJson,
  retargetSkeletonToMotionClip,
} from './engine/skeletonRetargeter';
import { attachKimodoFacialTracks } from './engine/kimodoExpressionMapper';
import { compileAutoDeformerTree } from './engine/autoRigCompiler';
import { worldDeltaToMeshLocalDelta } from './engine/deformerEvaluator';
import { Live2DWebGLRenderer } from './engine/webglRenderer';
import { PartsStripView } from './components/PartsStripView';
import { AutoDecomposeView } from './components/AutoDecomposeView';
import { MotionPanel } from './components/MotionPanel';
import { KimodoDraftRail, type KimodoDraftEntry } from './components/KimodoDraftRail';
import { LayersPanel } from './components/LayersPanel';
import { ModelSelector } from './components/ModelSelector';
import { DeformerPanel, type SaveStatus } from './components/DeformerPanel';
import {
  Live2DStage,
  type DeformerSelection,
  type Live2DStageHandle,
  type MeshBrushConfig,
} from './components/Live2DStage';
import { SwissSlider } from './components/SwissSlider';
import {
  addParamBindingToDeformer,
  applyArtMeshBrushStrokeInPlace,
  createDeformerNode,
  deleteDeformerNode,
  ensureArtMeshSculptBinding,
  getPartDrawOrderMap,
  movePartDrawOrder,
  removeParamBindingFromDeformer,
  reorderPartRelativeToTarget,
  reparentArtMeshNode,
  reparentDeformerNode,
  resetAllDrawOrders,
  setPartDrawOrder,
} from './utils/deformerOps';
import {
  cloneDeformerTree,
  enumerateBindingKeyforms,
  findMatchingKeyformIndex,
  findNearestKeyformEntry,
  isPhysicsOrAutoParam,
} from './utils/keyformHelpers';

interface ModelEntry {
  id: string;
  name: string;
  rigUrl: string;
  partCount: number;
  isDemo?: boolean;
  isBuiltIn?: boolean;
  zipUrl?: string;
}

const VALID_KIMODO_STATES: ReadonlySet<KimodoEngineState> = new Set([
  'offline',
  'booting',
  'weights_missing',
  'ready',
  'generating',
  'benchmark_mlx',
  'error',
]);

const OFFLINE_KIMODO_HEALTH: KimodoHealthResponse = {
  ok: false,
  state: 'offline',
  ready: false,
  engineMode: 'offline',
  modelId: null,
  skeleton: 'somaskel30',
  installCommand: 'npm run kimodo:install',
  startCommand: 'npm run kimodo:server',
  message: 'Kimodo 本地服务未启动',
  device: null,
  cache: null,
  savedMotionCount: 0,
};

const KIMODO_RETARGET_OPTIONS = {
  minForeshortenScale: 0.88,
  smoothWindow: 3,
} as const;

const SAMPLE_MODELS: ModelEntry[] = [
  { id: 'default', name: 'Mint Kemono（示例）', rigUrl: './model/rig.json', partCount: 49, isDemo: true, isBuiltIn: true },
  { id: 'katana_girl', name: '黑白太刀少女（示例）', rigUrl: './models/katana_girl/rig.json', partCount: 46, isDemo: true, isBuiltIn: true },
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

const MAX_UNDO_HISTORY = 60;

function resolveModelIdFromUrl(rigUrl: string, modelList: ModelEntry[]): string {
  const matched = modelList.find((m) => m.rigUrl === rigUrl);
  if (matched) return matched.id;
  const apiMatch = rigUrl.match(/\/api\/models\/([^/]+)\/files\//);
  if (apiMatch) return decodeURIComponent(apiMatch[1]);
  const staticMatch = rigUrl.match(/(?:^|\.?\/)models\/([^/]+)\//);
  if (staticMatch) return decodeURIComponent(staticMatch[1]);
  return 'default';
}

export default function App() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const stageRef = useRef<Live2DStageHandle | null>(null);
  const rendererRef = useRef<Live2DWebGLRenderer | null>(null);
  const physicsRef = useRef<Live2DPhysicsEngine>(new Live2DPhysicsEngine());
  const motionPlayerRef = useRef<Live2DMotionPlayer>(new Live2DMotionPlayer());
  const deformerTreeRef = useRef<DeformerTree | null>(null);
  const initialDeformerTreeRef = useRef<DeformerTree | null>(null);
  const manifestRef = useRef<RigManifest | null>(null);
  const pinnedManualParamsRef = useRef<Partial<ParamValues>>({});

  // Undo / Redo snapshot history & gesture-level coalescing refs
  const undoStackRef = useRef<DeformerTree[]>([]);
  const redoStackRef = useRef<DeformerTree[]>([]);
  const savedUndoDepthRef = useRef<number>(0);
  const gestureActiveRef = useRef<boolean>(false);
  const pendingGestureSnapshotRef = useRef<DeformerTree | null>(null);
  const saveToastTimerRef = useRef<number | null>(null);

  const [motionState, setMotionState] = useState<MotionPlaybackState>(() =>
    motionPlayerRef.current.getState()
  );
  const [customMotions, setCustomMotions] = useState<MotionClip[]>([]);
  const [draftQueue, setDraftQueue] = useState<string[]>([]);
  const [kimodoHealth, setKimodoHealth] = useState<KimodoHealthResponse | null>(null);
  const [kimodoGenerating, setKimodoGenerating] = useState<boolean>(false);
  const kimodoGeneratingRef = useRef<boolean>(false);
  const [kimodoMetrics, setKimodoMetrics] = useState<KimodoGenerateMetrics | null>(null);
  const [kimodoDrafts, setKimodoDrafts] = useState<KimodoDraftEntry[]>([]);
  const [kimodoDraftRailOpen, setKimodoDraftRailOpen] = useState<boolean>(false);

  const allMotions = useMemo(() => [...BUILTIN_MOTIONS, ...customMotions], [customMotions]);

  const [models, setModels] = useState<ModelEntry[]>(SAMPLE_MODELS);
  const [activeRigUrl, setActiveRigUrl] = useState<string>('./model/rig.json');
  const [currentModelId, setCurrentModelId] = useState<string>('default');
  const currentModelIdRef = useRef<string>('default');
  currentModelIdRef.current = currentModelId;
  const [serverOnline, setServerOnline] = useState<boolean>(false);
  const [hasServerKey, setHasServerKey] = useState<boolean>(false);

  const [view, setView] = useState<AppView>('stage');
  const [leftPanelOpen, setLeftPanelOpen] = useState<boolean>(true);
  const [inspectorOpen, setInspectorOpen] = useState<boolean>(true);
  const [inspectorTab, setInspectorTab] = useState<'params' | 'layers' | 'physics' | 'deformers'>('params');
  const [activeParamGroup, setActiveParamGroup] = useState<ParamGroupId>('head');

  // Deformer Tree inspector, ArtMesh sculpting, Undo/Redo & Save state
  const [deformerTree, setDeformerTree] = useState<DeformerTree | null>(null);
  const [deformerTreeVersion, setDeformerTreeVersion] = useState(0);
  const [selection, setSelection] = useState<DeformerSelection | null>(null);
  const [selectedBindingIndex, setSelectedBindingIndex] = useState(0);
  const [selectedKeyformIndex, setSelectedKeyformIndex] = useState(0);
  const [selectedMeshBindingIndex, setSelectedMeshBindingIndex] = useState(0);
  const selectedMeshBindingIndexRef = useRef(0);
  selectedMeshBindingIndexRef.current = selectedMeshBindingIndex;
  const [selectedMeshKeyformIndex, setSelectedMeshKeyformIndex] = useState(0);
  const [brushConfig, setBrushConfig] = useState<MeshBrushConfig>({
    enabled: false,
    mode: 'push',
    radiusPx: 55,
    strength: 0.6,
  });
  const brushConfigRef = useRef(brushConfig);
  brushConfigRef.current = brushConfig;

  const [undoCount, setUndoCount] = useState(0);
  const [redoCount, setRedoCount] = useState(0);
  const canUndo = undoCount > 0;
  const canRedo = redoCount > 0;
  const [isDeformerDirty, setIsDeformerDirty] = useState(false);
  const [saveStatus, setSaveStatus] = useState<SaveStatus>('idle');
  const [saveMessage, setSaveMessage] = useState('');

  const [showDeformerOverlay, setShowDeformerOverlay] = useState(false);
  const hasAutoOpenedOverlayRef = useRef(false);

  // Solo inspection
  const [soloPartId, setSoloPartId] = useState<string | null>(null);

  // Brief splash hairline on initial load (cheolhwi.space signature)
  const [splashScale, setSplashScale] = useState(0.2);
  const [splashDone, setSplashDone] = useState(false);

  const [manifest, setManifest] = useState<RigManifest | null>(null);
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
        manifestRef.current = data;
        setManifest(data);
        setSplashScale(0.75);

        const resolvedTree = data.deformerTree ?? compileAutoDeformerTree(data);
        const pristineTree = cloneDeformerTree(resolvedTree);
        const workingTree = cloneDeformerTree(resolvedTree);
        initialDeformerTreeRef.current = pristineTree;
        deformerTreeRef.current = workingTree;
        pinnedManualParamsRef.current = {};

        // Reset Undo/Redo history & dirty/save state cleanly on model load
        undoStackRef.current = [];
        redoStackRef.current = [];
        savedUndoDepthRef.current = 0;
        gestureActiveRef.current = false;
        pendingGestureSnapshotRef.current = null;
        if (saveToastTimerRef.current !== null) {
          window.clearTimeout(saveToastTimerRef.current);
          saveToastTimerRef.current = null;
        }
        setUndoCount(0);
        setRedoCount(0);
        setIsDeformerDirty(false);
        setSaveStatus('idle');
        setSaveMessage('');

        setDeformerTree(workingTree);
        setDeformerTreeVersion((v) => v + 1);
        const defaultDef =
          workingTree.deformers.find((d) => d.id === 'D_back_hair_9axis') ??
          workingTree.deformers.find((d) => d.type === 'warp') ??
          workingTree.deformers[0] ??
          null;
        setSelection(defaultDef ? { kind: 'deformer', id: defaultDef.id } : null);
        setSelectedBindingIndex(0);
        setSelectedKeyformIndex(0);
        setSelectedMeshBindingIndex(0);
        setSelectedMeshKeyformIndex(0);

        const initialStates: Record<string, { visible: boolean; opacity: number }> = {};
        for (const p of data.parts) {
          initialStates[p.id] = { visible: p.visible, opacity: p.opacity };
        }
        setPartStates(initialStates);

        if (canvasRef.current) {
          if (!rendererRef.current) {
            rendererRef.current = new Live2DWebGLRenderer(canvasRef.current);
          }
          await rendererRef.current.loadManifest({ ...data, deformerTree: workingTree });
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

  // Keep currentModelId synced whenever activeRigUrl or discovered model list changes
  useEffect(() => {
    const resolvedId = resolveModelIdFromUrl(activeRigUrl, models);
    setCurrentModelId(resolvedId);
    currentModelIdRef.current = resolvedId;
  }, [activeRigUrl, models]);

  useEffect(() => {
    return () => {
      if (saveToastTimerRef.current !== null) {
        window.clearTimeout(saveToastTimerRef.current);
      }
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
    let cursorHeadBodyScale = 1;
    const initialMotion = motionPlayerRef.current.getState();
    const lastSync = {
      playing: initialMotion.playing,
      activeClipId: initialMotion.activeClipId,
      queueIndex: initialMotion.queueIndex,
      loop: initialMotion.loop,
      ts: 0,
    };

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

      // Official Live2D Cubism Update Order:
      // 1) Base Expression -> 2) Motion Timeline -> 3) Additive Drag/Cursor Look -> 4) CubismBreath & EyeBlink -> 5) Physics3 -> 6) Pose & Render
      const basePose: ParamValues = { ...paramsRef.current };
      const t = now / 1000;
      const motionResult = motionPlayerRef.current.apply(dt, basePose);
      const effectiveParams: ParamValues = { ...motionResult.params };

      const targetCursorScale = motionResult.active ? 0.18 : 1;
      cursorHeadBodyScale += (targetCursorScale - cursorHeadBodyScale) * (1 - Math.exp(-8 * dt));

      const clampVal = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

      if (modeRef.current === 'cursor') {
        const cAlpha = 1 - Math.exp(-8.5 * dt);
        cursorSmooth.x += (pointerNormRef.current.x - cursorSmooth.x) * cAlpha;
        cursorSmooth.y += (pointerNormRef.current.y - cursorSmooth.y) * cAlpha;
        effectiveParams.ParamAngleX = clampVal(effectiveParams.ParamAngleX + cursorSmooth.x * 22 * cursorHeadBodyScale, -30, 30);
        effectiveParams.ParamAngleY = clampVal(effectiveParams.ParamAngleY - cursorSmooth.y * 16 * cursorHeadBodyScale, -30, 30);
        effectiveParams.ParamAngleZ = clampVal(effectiveParams.ParamAngleZ - cursorSmooth.x * 7.5 * cursorHeadBodyScale, -30, 30);
        effectiveParams.ParamBodyAngleX = clampVal(effectiveParams.ParamBodyAngleX + cursorSmooth.x * 9 * cursorHeadBodyScale, -15, 15);
        effectiveParams.ParamBodyAngleZ = clampVal(effectiveParams.ParamBodyAngleZ - cursorSmooth.x * 4.5 * cursorHeadBodyScale, -12, 12);
        const gazeScale = motionResult.active ? 0.22 : 1.0;
        effectiveParams.ParamEyeBallX = clampVal(effectiveParams.ParamEyeBallX + cursorSmooth.x * 0.88 * gazeScale, -1, 1);
        effectiveParams.ParamEyeBallY = clampVal(effectiveParams.ParamEyeBallY - cursorSmooth.y * 0.72 * gazeScale, -1, 1);
      } else if (modeRef.current === 'demo' && !motionResult.active) {
        effectiveParams.ParamAngleX = Math.sin(t * 0.85) * 16 + Math.sin(t * 0.37) * 5;
        effectiveParams.ParamAngleY = Math.sin(t * 0.62 + 0.5) * 10;
        effectiveParams.ParamAngleZ = Math.sin(t * 0.72 + 1.1) * 9;
        effectiveParams.ParamBodyAngleX = Math.sin(t * 0.85 - 0.35) * 8;
        effectiveParams.ParamBodyAngleZ = Math.sin(t * 0.72 + 0.7) * 5;
        effectiveParams.ParamEyeBallX = Math.sin(t * 1.15) * 0.65;
        effectiveParams.ParamEyeBallY = Math.sin(t * 0.82) * 0.35;
      }

      const allowAutoBlink = modeRef.current !== 'manual';
      const allowMicroIdlePose = modeRef.current !== 'manual' && !motionResult.active;
      const solved = physicsRef.current.update(
        dt,
        effectiveParams,
        physicsConfigRef.current,
        allowAutoBlink && !motionResult.drivesEyes,
        !motionResult.drivesBreath,
        allowMicroIdlePose
      );
      if (modeRef.current === 'manual') {
        const pinned = pinnedManualParamsRef.current;
        for (const k in pinned) {
          const key = k as ParamId;
          const v = pinned[key];
          if (typeof v === 'number') solved[key] = v;
        }
      }
      liveParamsRef.current = solved;

      const nextMotionState = motionResult.state;
      const discreteChanged =
        nextMotionState.playing !== lastSync.playing ||
        nextMotionState.activeClipId !== lastSync.activeClipId ||
        nextMotionState.queueIndex !== lastSync.queueIndex ||
        nextMotionState.loop !== lastSync.loop;
      if (discreteChanged || (nextMotionState.playing && now - lastSync.ts >= 65)) {
        lastSync.playing = nextMotionState.playing;
        lastSync.activeClipId = nextMotionState.activeClipId;
        lastSync.queueIndex = nextMotionState.queueIndex;
        lastSync.loop = nextMotionState.loop;
        lastSync.ts = now;
        setMotionState(nextMotionState);
      }

      rendererRef.current?.render(
        solved,
        renderOptionsRef.current,
        t,
        motionResult.boneOverrides
      );
      stageRef.current?.syncOverlay();
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, []);

  const applyExpression = useCallback((id: string) => {
    const preset = EXPRESSION_PRESETS.find((e) => e.id === id);
    if (!preset) return;
    pinnedManualParamsRef.current = {};
    setActiveExpr(id);
    setActiveVowel('REST');
    targetExprRef.current = preset.params;
    setParams((prev) => ({ ...prev, ...preset.params }));
  }, []);

  const applyVowel = useCallback((id: string, vowelParams: Partial<ParamValues>) => {
    pinnedManualParamsRef.current = {};
    setActiveVowel(id);
    targetExprRef.current = vowelParams;
    setParams((prev) => ({ ...prev, ...vowelParams }));
  }, []);

  const updateSingleParam = useCallback((id: ParamId, value: number) => {
    delete pinnedManualParamsRef.current[id];
    targetExprRef.current = null;
    paramsRef.current = { ...paramsRef.current, [id]: value };
    setParams((prev) => ({ ...prev, [id]: value }));
  }, []);

  const resetParamGroup = useCallback((group: ParamGroupId) => {
    const patch: Partial<ParamValues> = {};
    for (const d of PARAM_DEFINITIONS) {
      if (d.group === group && !d.readOnlyPhysics) {
        patch[d.id] = d.defaultValue;
        delete pinnedManualParamsRef.current[d.id];
      }
    }
    targetExprRef.current = null;
    paramsRef.current = { ...paramsRef.current, ...patch };
    setParams((prev) => ({ ...prev, ...patch }));
  }, []);

  const handlePlayMotion = useCallback((clipId: string) => {
    pinnedManualParamsRef.current = {};
    motionPlayerRef.current.play(clipId, { loop: motionPlayerRef.current.getState().loop });
    setMotionState(motionPlayerRef.current.getState());
  }, []);

  const handlePlayQueue = useCallback((ids: string[]) => {
    pinnedManualParamsRef.current = {};
    motionPlayerRef.current.playQueue(ids, { loop: motionPlayerRef.current.getState().loop });
    setMotionState(motionPlayerRef.current.getState());
  }, []);

  const handlePlayDefaultCombo = useCallback(() => {
    pinnedManualParamsRef.current = {};
    setDraftQueue(DEFAULT_COMBO_IDS);
    motionPlayerRef.current.playQueue(DEFAULT_COMBO_IDS, { loop: motionPlayerRef.current.getState().loop });
    setMotionState(motionPlayerRef.current.getState());
  }, []);

  const handleToggleMotionLoop = useCallback(() => {
    motionPlayerRef.current.setLoop(!motionPlayerRef.current.getState().loop);
    setMotionState(motionPlayerRef.current.getState());
  }, []);

  const handleStopMotion = useCallback(() => {
    motionPlayerRef.current.stop();
    setMotionState(motionPlayerRef.current.getState());
  }, []);

  const handleAddToQueue = useCallback((clipId: string) => {
    setDraftQueue((prev) => [...prev.slice(-11), clipId]);
  }, []);

  const handleRemoveFromQueue = useCallback((index: number) => {
    setDraftQueue((prev) => prev.filter((_, i) => i !== index));
  }, []);

  const handleClearQueue = useCallback(() => {
    setDraftQueue([]);
  }, []);

  const registerCustomClips = useCallback((clips: MotionClip[]) => {
    if (clips.length === 0) return;
    for (const clip of clips) {
      motionPlayerRef.current.registerClip(clip);
    }
    setCustomMotions((prev) => {
      const next = [...prev];
      for (const clip of clips) {
        const idx = next.findIndex((c) => c.id === clip.id);
        if (idx >= 0) next[idx] = clip;
        else next.push(clip);
      }
      return next;
    });
  }, []);

  const registerAndPlayCustomClips = useCallback(
    (clips: MotionClip[]) => {
      if (clips.length === 0) return;
      registerCustomClips(clips);
      pinnedManualParamsRef.current = {};
      motionPlayerRef.current.play(clips[0].id, {
        loop: motionPlayerRef.current.getState().loop,
      });
      setMotionState(motionPlayerRef.current.getState());
    },
    [registerCustomClips]
  );

  const refreshKimodoHealth = useCallback(async () => {
    try {
      const res = await fetch('/api/kimodo/health', { cache: 'no-cache' });
      const ct = res.headers.get('content-type') || '';
      if (!res.ok || !ct.includes('application/json')) {
        setKimodoHealth(OFFLINE_KIMODO_HEALTH);
        return;
      }
      const data = (await res.json()) as Partial<KimodoHealthResponse>;
      if (data && typeof data.state === 'string' && VALID_KIMODO_STATES.has(data.state)) {
        setKimodoHealth({ ...OFFLINE_KIMODO_HEALTH, ...data });
      } else {
        setKimodoHealth(OFFLINE_KIMODO_HEALTH);
      }
    } catch {
      setKimodoHealth(OFFLINE_KIMODO_HEALTH);
    }
  }, []);

  useEffect(() => {
    let cancelled = false;

    async function initKimodo() {
      await refreshKimodoHealth();
      if (cancelled) return;

      try {
        const listRes = await fetch('/api/kimodo/motions', { cache: 'no-cache' });
        const listCt = listRes.headers.get('content-type') || '';
        if (!listRes.ok || !listCt.includes('application/json')) return;

        const listData = (await listRes.json()) as
          | KimodoSavedMotionMeta[]
          | { motions?: KimodoSavedMotionMeta[] };
        const items = Array.isArray(listData)
          ? listData
          : Array.isArray(listData?.motions)
            ? listData.motions
            : [];
        if (cancelled || items.length === 0) return;

        const promotedClips: MotionClip[] = [];
        const draftEntries: KimodoDraftEntry[] = [];
        for (const meta of items) {
          if (cancelled || !meta?.id) continue;
          try {
            const motionRes = await fetch(
              `/api/kimodo/motions/${encodeURIComponent(meta.id)}`,
              { cache: 'no-cache' }
            );
            const motionCt = motionRes.headers.get('content-type') || '';
            if (!motionRes.ok || !motionCt.includes('application/json')) continue;
            const payload = (await motionRes.json()) as
              | KimodoMotionPayload
              | { motion?: KimodoMotionPayload };
            const motionData =
              payload && typeof payload === 'object' && 'motion' in payload && payload.motion
                ? payload.motion
                : payload;
            const rawLabel = meta.name || meta.prompt || meta.id;
            const cleanTitle = rawLabel.replace(/^Kimodo:\s*/i, '').trim() || rawLabel;
            const motionPrompt =
              motionData &&
              typeof motionData === 'object' &&
              'prompt' in motionData &&
              typeof motionData.prompt === 'string'
                ? motionData.prompt.trim()
                : '';
            const promptText = meta.prompt || motionPrompt || cleanTitle;
            const seq = parseKimodoJson(motionData, cleanTitle);
            const retargeted = attachKimodoFacialTracks(
              retargetSkeletonToMotionClip(seq, manifestRef.current, KIMODO_RETARGET_OPTIONS),
              promptText
            );
            const clip: MotionClip = {
              ...retargeted,
              id: meta.id.startsWith('kimodo_') ? meta.id : `kimodo_${meta.id}`,
              name: cleanTitle,
              nameZh: cleanTitle,
            };
            motionPlayerRef.current.registerClip(clip);
            if (meta.promoted) {
              promotedClips.push(clip);
            } else {
              draftEntries.push({
                savedId: meta.id,
                clip,
                prompt: meta.prompt || cleanTitle,
                createdAt: meta.createdAt || '',
                frames: meta.frames || Math.round(clip.duration * 30),
              });
            }
          } catch {
            // Skip unreadable saved clip
          }
        }

        if (!cancelled) {
          if (promotedClips.length > 0) {
            registerCustomClips(promotedClips);
          }
          if (draftEntries.length > 0) {
            setKimodoDrafts(draftEntries);
            setKimodoDraftRailOpen(true);
          }
        }
      } catch {
        // Server offline or Kimodo endpoints unavailable
      }
    }

    void initKimodo();
    return () => {
      cancelled = true;
    };
  }, [refreshKimodoHealth, registerCustomClips]);

  const handleGenerateKimodo = useCallback(
    async (req: KimodoGenerateRequest) => {
      if (kimodoGeneratingRef.current) {
        return { ok: false, error: '正在生成动作，请稍候…' };
      }
      kimodoGeneratingRef.current = true;
      setKimodoGenerating(true);
      try {
        const res = await fetch('/api/kimodo/generate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(req),
        });
        const ct = res.headers.get('content-type') || '';
        if (!ct.includes('application/json')) {
          throw new Error(`Kimodo 服务未返回 JSON (HTTP ${res.status})`);
        }
        const data = (await res.json()) as Partial<KimodoGenerateResponse> & { error?: string };
        if (!res.ok || !data.ok || !data.motion) {
          throw new Error(data.error || `Kimodo 生成失败 (HTTP ${res.status})`);
        }

        const rawLabel = data.saved?.name || req.prompt.trim() || 'Kimodo Motion';
        const cleanTitle = rawLabel.replace(/^Kimodo:\s*/i, '').trim() || rawLabel;
        const promptText =
          req.prompt.trim() || data.saved?.prompt || data.motion.prompt || cleanTitle;
        const seq = parseKimodoJson(data.motion, cleanTitle);
        const retargeted = attachKimodoFacialTracks(
          retargetSkeletonToMotionClip(seq, manifestRef.current, KIMODO_RETARGET_OPTIONS),
          promptText
        );
        const savedId = data.saved?.id || `local_${Date.now()}`;
        const clip: MotionClip = {
          ...retargeted,
          id: savedId.startsWith('kimodo_') ? savedId : `kimodo_${savedId}`,
          name: cleanTitle,
          nameZh: cleanTitle,
        };

        // Preview immediately on stage, but stage in the right-side draft rail until confirmed via +
        motionPlayerRef.current.registerClip(clip);
        pinnedManualParamsRef.current = {};
        motionPlayerRef.current.play(clip.id, {
          loop: motionPlayerRef.current.getState().loop,
        });
        setMotionState(motionPlayerRef.current.getState());
        setKimodoDrafts((prev) => [
          {
            savedId,
            clip,
            prompt: req.prompt.trim(),
            createdAt: data.saved?.createdAt || new Date().toISOString(),
            frames: data.saved?.frames || data.metrics?.frames || Math.round(clip.duration * 30),
          },
          ...prev.filter((item) => item.savedId !== savedId),
        ]);
        setKimodoDraftRailOpen(true);

        if (data.metrics) {
          setKimodoMetrics(data.metrics);
        }
        void refreshKimodoHealth();
        return { ok: true, label: clip.nameZh, metrics: data.metrics };
      } catch (err) {
        return { ok: false, error: err instanceof Error ? err.message : String(err) };
      } finally {
        kimodoGeneratingRef.current = false;
        setKimodoGenerating(false);
      }
    },
    [refreshKimodoHealth]
  );

  const handlePromoteKimodoDraft = useCallback(
    async (savedId: string) => {
      const target = kimodoDrafts.find((d) => d.savedId === savedId);
      if (!target) return;
      try {
        await fetch(`/api/kimodo/motions/${encodeURIComponent(savedId)}`, {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ promoted: true, name: target.clip.nameZh }),
        });
      } catch {
        // Still promote in local session if backend temporarily unavailable
      }
      registerCustomClips([target.clip]);
      setKimodoDrafts((prev) => prev.filter((d) => d.savedId !== savedId));
    },
    [kimodoDrafts, registerCustomClips]
  );

  const handleDeleteKimodoDraft = useCallback(
    async (savedId: string) => {
      const target = kimodoDrafts.find((d) => d.savedId === savedId);
      if (target && motionPlayerRef.current.getState().activeClipId === target.clip.id) {
        motionPlayerRef.current.stop();
        setMotionState(motionPlayerRef.current.getState());
      }
      setKimodoDrafts((prev) => prev.filter((d) => d.savedId !== savedId));
      try {
        await fetch(`/api/kimodo/motions/${encodeURIComponent(savedId)}`, { method: 'DELETE' });
        void refreshKimodoHealth();
      } catch {
        // Ignore network failure on cleanup
      }
    },
    [kimodoDrafts, refreshKimodoHealth]
  );

  const handleClearKimodoDrafts = useCallback(async () => {
    const toDelete = [...kimodoDrafts];
    const activeId = motionPlayerRef.current.getState().activeClipId;
    if (activeId && toDelete.some((d) => d.clip.id === activeId)) {
      motionPlayerRef.current.stop();
      setMotionState(motionPlayerRef.current.getState());
    }
    setKimodoDrafts([]);
    await Promise.allSettled(
      toDelete.map((d) =>
        fetch(`/api/kimodo/motions/${encodeURIComponent(d.savedId)}`, { method: 'DELETE' })
      )
    );
    void refreshKimodoHealth();
  }, [kimodoDrafts, refreshKimodoHealth]);

  const handleRemoveCustomMotion = useCallback(
    (clipId: string) => {
      if (motionPlayerRef.current.getState().activeClipId === clipId) {
        motionPlayerRef.current.stop();
        setMotionState(motionPlayerRef.current.getState());
      }
      setCustomMotions((prev) => prev.filter((c) => c.id !== clipId));
      setDraftQueue((prev) => prev.filter((id) => id !== clipId));
      const savedId = clipId.startsWith('kimodo_') ? clipId.slice('kimodo_'.length) : clipId;
      void fetch(`/api/kimodo/motions/${encodeURIComponent(savedId)}`, { method: 'DELETE' })
        .then(() => refreshKimodoHealth())
        .catch(() => undefined);
    },
    [refreshKimodoHealth]
  );

  const handleImportMotionFiles = useCallback(
    async (files: FileList) => {
      const importedClips: MotionClip[] = [];
      let lastErr: string | undefined;

      for (const file of Array.from(files)) {
        try {
          const text = await file.text();
          const lowerName = file.name.toLowerCase();
          const baseName =
            file.name
              .replace(/\.motion3\.json$/i, '')
              .replace(/\.(json|bvh|csv)$/i, '')
              .trim() || 'Imported Motion';

          let clip: MotionClip;

          if (lowerName.endsWith('.bvh')) {
            const seq = parseBvh(text, baseName);
            clip = retargetSkeletonToMotionClip(seq, manifestRef.current);
          } else if (lowerName.endsWith('.csv')) {
            clip = parseAudio2FaceCsv(text, file.name);
          } else {
            const parsed = JSON.parse(text) as unknown;
            if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
              throw new Error(`无法识别的 JSON 动作格式: ${file.name}`);
            }
            const obj = parsed as Record<string, unknown>;
            const isCubism = 'Meta' in obj || 'Curves' in obj;
            const hasExplicitKimodo =
              'posed_joints' in obj ||
              'joints' in obj ||
              'positions' in obj ||
              'joint_positions' in obj;
            const hasFramesArray = Array.isArray(obj.frames) && obj.frames.length > 0;
            const framesAreNestedNumbers =
              hasFramesArray && Array.isArray((obj.frames as unknown[])[0]);
            const isArkit =
              'blendshapes' in obj ||
              'blendShapes' in obj ||
              'weightMat' in obj ||
              'facemask' in obj ||
              'faceMask' in obj ||
              'facsNames' in obj ||
              (hasFramesArray && !framesAreNestedNumbers);

            if (isCubism) {
              clip = parseMotion3Json(obj, file.name);
            } else if (hasExplicitKimodo || framesAreNestedNumbers) {
              const seq = parseKimodoJson(obj, baseName);
              const promptText =
                typeof obj.prompt === 'string' && obj.prompt.trim()
                  ? obj.prompt.trim()
                  : typeof obj.name === 'string' && obj.name.trim()
                    ? obj.name.trim()
                    : baseName;
              const retargeted = retargetSkeletonToMotionClip(
                seq,
                manifestRef.current,
                KIMODO_RETARGET_OPTIONS
              );
              clip = attachKimodoFacialTracks(retargeted, promptText);
            } else if (isArkit) {
              clip = parseArkitJson(obj, baseName);
            } else {
              throw new Error(
                `未识别的 JSON 动作文件（支持 .motion3.json / Kimodo JSON / Audio2Face ARKit-52 JSON）: ${file.name}`
              );
            }
          }

          importedClips.push(clip);
        } catch (err) {
          lastErr = err instanceof Error ? err.message : String(err);
        }
      }

      if (importedClips.length > 0) {
        registerAndPlayCustomClips(importedClips);
      }

      const firstFmt = importedClips[0]?.sourceFormat?.toUpperCase();
      return {
        imported: importedClips.length,
        label: firstFmt,
        error: importedClips.length === 0 ? lastErr : undefined,
      };
    },
    [registerAndPlayCustomClips]
  );

  const handleLoadAiSample = useCallback(
    async (kind: 'bvh' | 'arkit') => {
      try {
        if (kind === 'bvh') {
          const res = await fetch('./samples/kimodo_upper_wave.bvh', { cache: 'no-cache' });
          if (!res.ok) throw new Error(`加载 BVH 示例失败 (HTTP ${res.status})`);
          const text = await res.text();
          if (text.trimStart().startsWith('<')) {
            throw new Error('未找到 BVH 示例文件 (./samples/kimodo_upper_wave.bvh)');
          }
          const seq = parseBvh(text, 'BVH 挥手示例');
          const clip = retargetSkeletonToMotionClip(seq, manifestRef.current);
          registerAndPlayCustomClips([clip]);
          return { ok: true, label: clip.nameZh };
        }

        const res = await fetch('./samples/audio2face_arkit52_greeting.csv', {
          cache: 'no-cache',
        });
        if (!res.ok) throw new Error(`加载 ARKit 示例失败 (HTTP ${res.status})`);
        const text = await res.text();
        if (text.trimStart().startsWith('<')) {
          throw new Error('未找到 ARKit 示例文件 (./samples/audio2face_arkit52_greeting.csv)');
        }
        const clip = parseAudio2FaceCsv(text, 'ARKit 问候示例');
        registerAndPlayCustomClips([clip]);
        return { ok: true, label: clip.nameZh };
      } catch (err) {
        return { ok: false, error: err instanceof Error ? err.message : String(err) };
      }
    },
    [registerAndPlayCustomClips]
  );

  const handleReset = useCallback(() => {
    const def = createDefaultParams();
    paramsRef.current = def;
    pinnedManualParamsRef.current = {};
    targetExprRef.current = null;
    setParams(def);
    setActiveExpr('default');
    setActiveVowel('REST');
    setSoloPartId(null);
    motionPlayerRef.current.stop();
    setMotionState(motionPlayerRef.current.getState());
    physicsRef.current.reset();
    setRenderOptions((o) => ({ ...o, zoom: 0.94, panX: 0, panY: 0, explode: 0 }));
    if (manifest) {
      const next: Record<string, { visible: boolean; opacity: number }> = {};
      for (const p of manifest.parts) next[p.id] = { visible: true, opacity: 1 };
      setPartStates(next);
    }
  }, [manifest]);

  const syncHistoryState = useCallback(() => {
    const uLen = undoStackRef.current.length;
    const rLen = redoStackRef.current.length;
    setUndoCount(uLen);
    setRedoCount(rLen);
    setIsDeformerDirty(uLen !== savedUndoDepthRef.current);
  }, []);

  const pushUndoSnapshot = useCallback(
    (prevTreeSnapshot: DeformerTree) => {
      const stack = undoStackRef.current;
      if (savedUndoDepthRef.current > stack.length) {
        savedUndoDepthRef.current = -1;
      }
      stack.push(prevTreeSnapshot);
      if (stack.length > MAX_UNDO_HISTORY) {
        stack.shift();
        if (savedUndoDepthRef.current >= 0) {
          savedUndoDepthRef.current -= 1;
        }
      }
      redoStackRef.current = [];
      setSaveStatus((prev) => (prev === 'saved' ? 'idle' : prev));
      setSaveMessage((prev) => (prev === '已写回 rig.json' ? '' : prev));
      syncHistoryState();
    },
    [syncHistoryState]
  );

  const handleBeginGestureUndo = useCallback(() => {
    const tree = deformerTreeRef.current;
    gestureActiveRef.current = true;
    pendingGestureSnapshotRef.current = tree ? cloneDeformerTree(tree) : null;
  }, []);

  const consumeGestureUndoIfPending = useCallback(() => {
    if (pendingGestureSnapshotRef.current) {
      const snap = pendingGestureSnapshotRef.current;
      pendingGestureSnapshotRef.current = null;
      pushUndoSnapshot(snap);
    } else if (!gestureActiveRef.current && deformerTreeRef.current) {
      pushUndoSnapshot(cloneDeformerTree(deformerTreeRef.current));
    }
  }, [pushUndoSnapshot]);

  const handleEndGestureUndo = useCallback(() => {
    gestureActiveRef.current = false;
    pendingGestureSnapshotRef.current = null;
  }, []);

  const applyTreeSnapshot = useCallback((nextTree: DeformerTree, validateSelection = false) => {
    deformerTreeRef.current = nextTree;
    setDeformerTree(nextTree);
    rendererRef.current?.setDeformerTree(nextTree);
    rendererRef.current?.render(liveParamsRef.current, renderOptionsRef.current);
    stageRef.current?.syncOverlay();
    setDeformerTreeVersion((v) => v + 1);

    if (validateSelection) {
      setSelection((prev) => {
        if (!prev) {
          return nextTree.deformers[0] ? { kind: 'deformer', id: nextTree.deformers[0].id } : null;
        }
        if (prev.kind === 'deformer' && !nextTree.deformers.some((d) => d.id === prev.id)) {
          return nextTree.deformers[0] ? { kind: 'deformer', id: nextTree.deformers[0].id } : null;
        }
        if (prev.kind === 'mesh' && !nextTree.artMeshes.some((m) => m.partId === prev.partId)) {
          return nextTree.deformers[0] ? { kind: 'deformer', id: nextTree.deformers[0].id } : null;
        }
        return prev;
      });
    }
  }, []);

  const handleUndo = useCallback(() => {
    const curTree = deformerTreeRef.current;
    if (!curTree || undoStackRef.current.length === 0) return;
    gestureActiveRef.current = false;
    pendingGestureSnapshotRef.current = null;

    const prevTree = undoStackRef.current.pop()!;
    redoStackRef.current.push(cloneDeformerTree(curTree));
    if (redoStackRef.current.length > MAX_UNDO_HISTORY) {
      redoStackRef.current.shift();
    }
    applyTreeSnapshot(prevTree, true);
    syncHistoryState();
  }, [applyTreeSnapshot, syncHistoryState]);

  const handleRedo = useCallback(() => {
    const curTree = deformerTreeRef.current;
    if (!curTree || redoStackRef.current.length === 0) return;
    gestureActiveRef.current = false;
    pendingGestureSnapshotRef.current = null;

    const nextTree = redoStackRef.current.pop()!;
    const existingIds = new Set(curTree.deformers.map((d) => d.id));
    const recreatedDeformer = nextTree.deformers.find((d) => !existingIds.has(d.id));
    undoStackRef.current.push(cloneDeformerTree(curTree));
    if (undoStackRef.current.length > MAX_UNDO_HISTORY) {
      undoStackRef.current.shift();
    }
    applyTreeSnapshot(nextTree, !recreatedDeformer);
    if (recreatedDeformer) {
      setSelection({ kind: 'deformer', id: recreatedDeformer.id });
      setSelectedBindingIndex(0);
      setSelectedKeyformIndex(0);
    }
    syncHistoryState();
  }, [applyTreeSnapshot, syncHistoryState]);

  // Global keyboard shortcuts for Undo (Cmd/Ctrl+Z) & Redo (Cmd/Ctrl+Shift+Z or Ctrl+Y)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName;
      if (
        tag === 'INPUT' ||
        tag === 'TEXTAREA' ||
        tag === 'SELECT' ||
        target?.isContentEditable
      ) {
        return;
      }
      const mod = e.metaKey || e.ctrlKey;
      if (!mod || e.altKey) return;
      const key = e.key.toLowerCase();
      if (key === 'z' && !e.shiftKey) {
        e.preventDefault();
        handleUndo();
      } else if ((key === 'z' && e.shiftKey) || (e.ctrlKey && !e.metaKey && key === 'y')) {
        e.preventDefault();
        handleRedo();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleUndo, handleRedo]);

  const handleSaveDeformerTreeToDisk = useCallback(async () => {
    const tree = deformerTreeRef.current;
    if (!tree) return;
    const modelId = currentModelIdRef.current || 'default';

    if (saveToastTimerRef.current !== null) {
      window.clearTimeout(saveToastTimerRef.current);
      saveToastTimerRef.current = null;
    }

    setSaveStatus('saving');
    setSaveMessage('');

    try {
      const res = await fetch(`/api/models/${encodeURIComponent(modelId)}/deformer-tree`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ deformerTree: tree }),
      });

      const contentType = res.headers.get('content-type') || '';
      if (!contentType.includes('application/json')) {
        throw new Error('SERVER_UNAVAILABLE');
      }

      const payload = (await res.json()) as { ok?: boolean; error?: string };
      if (!res.ok || !payload.ok) {
        if (res.status >= 500 || res.status === 404) {
          throw new Error(payload.error || 'SERVER_UNAVAILABLE');
        }
        setSaveStatus('error');
        setSaveMessage(payload.error ? `保存失败：${payload.error}` : '保存失败，请检查变形器树结构');
        return;
      }

      const savedClone = cloneDeformerTree(tree);
      if (manifestRef.current) {
        manifestRef.current = { ...manifestRef.current, deformerTree: savedClone };
      }
      setManifest((prev) => (prev ? { ...prev, deformerTree: savedClone } : prev));
      savedUndoDepthRef.current = undoStackRef.current.length;
      setIsDeformerDirty(false);
      setSaveStatus('saved');
      setSaveMessage('已写回 rig.json');

      saveToastTimerRef.current = window.setTimeout(() => {
        setSaveStatus((cur) => (cur === 'saved' ? 'idle' : cur));
        setSaveMessage((cur) => (cur === '已写回 rig.json' ? '' : cur));
        saveToastTimerRef.current = null;
      }, 3000);
    } catch {
      setSaveStatus('error');
      setSaveMessage('写盘接口不可用，请使用 npm run studio 启动本地服务，或点击「导出 JSON」保存');
    }
  }, []);

  const handleSelectNode = useCallback((nextSelection: DeformerSelection) => {
    setSelection(nextSelection);
    if (nextSelection.kind === 'deformer') {
      setSelectedBindingIndex(0);
      setSelectedKeyformIndex(0);
    } else {
      const tree = deformerTreeRef.current;
      const partMeta = manifestRef.current?.parts.find((p) => p.id === nextSelection.partId);
      const meshNode = tree?.artMeshes.find((m) => m.partId === nextSelection.partId);
      let firstSculptIdx = 0;
      if (meshNode && partMeta) {
        const vertCount = (Math.max(2, partMeta.meshCols) + 1) * (Math.max(2, partMeta.meshRows) + 1);
        const found = meshNode.bindings.findIndex(
          (b) =>
            b.gridCols === undefined &&
            b.gridRows === undefined &&
            b.keyforms.length > 0 &&
            b.keyforms.every(
              (kf) =>
                Array.isArray(kf.dx) &&
                kf.dx.length === vertCount &&
                Array.isArray(kf.dy) &&
                kf.dy.length === vertCount
            )
        );
        if (found >= 0) firstSculptIdx = found;
      }
      setSelectedMeshBindingIndex(firstSculptIdx);
      selectedMeshBindingIndexRef.current = firstSculptIdx;
      setSelectedMeshKeyformIndex(0);
    }
  }, []);

  const handleSelectBinding = useCallback((index: number) => {
    setSelectedBindingIndex(index);
    setSelectedKeyformIndex(0);
  }, []);

  const applyManualParamSnap = useCallback((paramPatch: Partial<ParamValues>) => {
    motionPlayerRef.current.stop();
    setMotionState(motionPlayerRef.current.getState());
    targetExprRef.current = null;
    modeRef.current = 'manual';
    setMode('manual');

    const nextPinned: Partial<ParamValues> = {};
    for (const [k, v] of Object.entries(paramPatch)) {
      const pid = k as ParamId;
      if (typeof v === 'number' && isPhysicsOrAutoParam(pid)) {
        nextPinned[pid] = v;
      }
    }
    pinnedManualParamsRef.current = nextPinned;

    const mergedParams: ParamValues = { ...paramsRef.current, ...paramPatch };
    paramsRef.current = mergedParams;
    liveParamsRef.current = { ...liveParamsRef.current, ...paramPatch };
    setParams(mergedParams);

    rendererRef.current?.render(liveParamsRef.current, renderOptionsRef.current);
    stageRef.current?.syncOverlay();
  }, []);

  const handleSnapKeyform = useCallback(
    (bindingIndex: number, keyformIndex: number, paramPatch: Partial<ParamValues>) => {
      setSelectedBindingIndex(bindingIndex);
      setSelectedKeyformIndex(keyformIndex);
      applyManualParamSnap(paramPatch);
    },
    [applyManualParamSnap]
  );

  const handleSelectMeshBinding = useCallback((bindingIndex: number) => {
    setSelectedMeshBindingIndex(bindingIndex);
    selectedMeshBindingIndexRef.current = bindingIndex;
    setSelectedMeshKeyformIndex(0);
  }, []);

  const handleSnapMeshKeyform = useCallback(
    (bindingIndex: number, keyformIndex: number, paramPatch: Partial<ParamValues>) => {
      setSelectedMeshBindingIndex(bindingIndex);
      selectedMeshBindingIndexRef.current = bindingIndex;
      setSelectedMeshKeyformIndex(keyformIndex);
      applyManualParamSnap(paramPatch);
    },
    [applyManualParamSnap]
  );

  const handleCreateDeformer = useCallback(
    (opts: {
      type: 'rotation' | 'warp';
      parentId: string | null;
      nameZh: string;
      paramId?: ParamId;
    }) => {
      const tree = deformerTreeRef.current;
      if (!tree) return;
      const canvasW = manifestRef.current?.canvasWidth ?? 876;
      const canvasH = manifestRef.current?.canvasHeight ?? 1168;
      const parentNode = opts.parentId
        ? tree.deformers.find((d) => d.id === opts.parentId)
        : undefined;

      const origin: [number, number] =
        parentNode?.type === 'rotation'
          ? [parentNode.origin[0], parentNode.origin[1]]
          : parentNode?.type === 'warp'
            ? [
                parentNode.bounds.x + parentNode.bounds.w * 0.5,
                parentNode.bounds.y + parentNode.bounds.h * 0.5,
              ]
            : [canvasW * 0.5, canvasH * 0.45];

      const bounds =
        parentNode?.type === 'warp'
          ? { ...parentNode.bounds }
          : {
              x: Math.round(origin[0] - canvasW * 0.2),
              y: Math.round(origin[1] - canvasH * 0.16),
              w: Math.round(canvasW * 0.4),
              h: Math.round(canvasH * 0.32),
            };

      pushUndoSnapshot(cloneDeformerTree(tree));
      const { tree: nextTree, createdId } = createDeformerNode(tree, {
        type: opts.type,
        parentId: opts.parentId,
        nameZh: opts.nameZh,
        origin,
        bounds,
        cols: 3,
        rows: 3,
        paramId: opts.paramId,
      });
      applyTreeSnapshot(nextTree);
      setSelection({ kind: 'deformer', id: createdId });
      setSelectedBindingIndex(0);
      setSelectedKeyformIndex(0);
      setShowDeformerOverlay(true);
    },
    [pushUndoSnapshot, applyTreeSnapshot]
  );

  const handleDeleteDeformer = useCallback(
    (deformerId: string) => {
      const tree = deformerTreeRef.current;
      if (!tree || !tree.deformers.some((d) => d.id === deformerId)) return;
      pushUndoSnapshot(cloneDeformerTree(tree));
      const nextTree = deleteDeformerNode(tree, deformerId);
      applyTreeSnapshot(nextTree, true);
      setSelectedBindingIndex(0);
      setSelectedKeyformIndex(0);
    },
    [pushUndoSnapshot, applyTreeSnapshot]
  );

  const handleReparentDeformer = useCallback(
    (deformerId: string, newParentId: string | null) => {
      const tree = deformerTreeRef.current;
      if (!tree) return;
      const nextTree = reparentDeformerNode(tree, deformerId, newParentId);
      if (!nextTree) return;
      pushUndoSnapshot(cloneDeformerTree(tree));
      applyTreeSnapshot(nextTree);
    },
    [pushUndoSnapshot, applyTreeSnapshot]
  );

  const handleReparentArtMesh = useCallback(
    (partId: string, newParentDeformerId: string | null) => {
      const tree = deformerTreeRef.current;
      if (!tree) return;
      const currentMesh = tree.artMeshes.find((m) => m.partId === partId);
      if (!currentMesh || currentMesh.parentDeformerId === newParentDeformerId) return;
      const nextTree = reparentArtMeshNode(tree, partId, newParentDeformerId);
      if (!nextTree) return;
      pushUndoSnapshot(cloneDeformerTree(tree));
      applyTreeSnapshot(nextTree);
    },
    [pushUndoSnapshot, applyTreeSnapshot]
  );

  const handleAddDeformerBinding = useCallback(
    (deformerId: string, paramIds: ParamId[]) => {
      const tree = deformerTreeRef.current;
      if (!tree) return;
      pushUndoSnapshot(cloneDeformerTree(tree));
      const { tree: nextTree, bindingIndex } = addParamBindingToDeformer(tree, deformerId, paramIds);
      applyTreeSnapshot(nextTree);
      if (bindingIndex >= 0) {
        setSelectedBindingIndex(bindingIndex);
        setSelectedKeyformIndex(0);
      }
    },
    [pushUndoSnapshot, applyTreeSnapshot]
  );

  const handleRemoveDeformerBinding = useCallback(
    (deformerId: string, bindingIndex: number) => {
      const tree = deformerTreeRef.current;
      if (!tree) return;
      const node = tree.deformers.find((d) => d.id === deformerId);
      if (!node || bindingIndex < 0 || bindingIndex >= node.bindings.length) return;
      pushUndoSnapshot(cloneDeformerTree(tree));
      const nextTree = removeParamBindingFromDeformer(tree, deformerId, bindingIndex);
      applyTreeSnapshot(nextTree);
      setSelectedBindingIndex((prev) => Math.max(0, Math.min(prev, node.bindings.length - 2)));
      setSelectedKeyformIndex(0);
    },
    [pushUndoSnapshot, applyTreeSnapshot]
  );

  const handleEnsureMeshSculptBinding = useCallback(
    (partId: string, paramIds: ParamId[]) => {
      const tree = deformerTreeRef.current;
      const partMeta = manifestRef.current?.parts.find((p) => p.id === partId);
      if (!tree || !partMeta) return;

      const prevCount = tree.artMeshes.find((m) => m.partId === partId)?.bindings.length ?? 0;
      const { tree: nextTree, bindingIndex } = ensureArtMeshSculptBinding(tree, partMeta, paramIds);
      const nextCount = nextTree.artMeshes.find((m) => m.partId === partId)?.bindings.length ?? 0;

      if (nextCount > prevCount) {
        pushUndoSnapshot(cloneDeformerTree(tree));
        applyTreeSnapshot(nextTree);
      }
      setSelectedMeshBindingIndex(bindingIndex);
      selectedMeshBindingIndexRef.current = bindingIndex;
      setSelectedMeshKeyformIndex(0);
    },
    [pushUndoSnapshot, applyTreeSnapshot]
  );

  const handleResetMeshKeyform = useCallback(
    (partId: string, bindingIndex: number, keyformIndex: number) => {
      const tree = deformerTreeRef.current;
      if (!tree) return;
      const meshNode = tree.artMeshes.find((m) => m.partId === partId);
      const kf = meshNode?.bindings[bindingIndex]?.keyforms[keyformIndex];
      if (!kf) return;

      pushUndoSnapshot(cloneDeformerTree(tree));
      if (Array.isArray(kf.dx)) kf.dx.fill(0);
      if (Array.isArray(kf.dy)) kf.dy.fill(0);
      rendererRef.current?.setDeformerTree(tree);
      rendererRef.current?.render(liveParamsRef.current, renderOptionsRef.current);
      stageRef.current?.syncOverlay();
      setDeformerTreeVersion((v) => v + 1);
    },
    [pushUndoSnapshot]
  );

  const handlePrepareMeshBrushStroke = useCallback(
    (partId: string): { bindingIndex: number; keyformIndex: number } | null => {
      let tree = deformerTreeRef.current;
      const partMeta = manifestRef.current?.parts.find((p) => p.id === partId);
      if (!tree || !partMeta) return null;

      handleBeginGestureUndo();

      const vertCount =
        (Math.max(2, partMeta.meshCols) + 1) * (Math.max(2, partMeta.meshRows) + 1);
      const isSculptable = (b: { gridCols?: number; gridRows?: number; keyforms: { dx?: number[]; dy?: number[] }[] } | undefined) =>
        Boolean(
          b &&
            b.gridCols === undefined &&
            b.gridRows === undefined &&
            b.keyforms.length > 0 &&
            b.keyforms.every(
              (kf) =>
                Array.isArray(kf.dx) &&
                kf.dx.length === vertCount &&
                Array.isArray(kf.dy) &&
                kf.dy.length === vertCount
            )
        );

      let meshNode = tree.artMeshes.find((m) => m.partId === partId);
      let targetBindingIndex = selectedMeshBindingIndexRef.current;

      if (!meshNode || !isSculptable(meshNode.bindings[targetBindingIndex])) {
        const existingIdx = meshNode
          ? meshNode.bindings.findIndex((b) => isSculptable(b))
          : -1;
        if (existingIdx >= 0) {
          targetBindingIndex = existingIdx;
        } else {
          const created = ensureArtMeshSculptBinding(tree, partMeta, []);
          consumeGestureUndoIfPending();
          tree = created.tree;
          targetBindingIndex = created.bindingIndex;
          deformerTreeRef.current = tree;
          setDeformerTree(tree);
          rendererRef.current?.setDeformerTree(tree);
          meshNode = tree.artMeshes.find((m) => m.partId === partId);
        }
      }

      const binding = meshNode?.bindings[targetBindingIndex];
      if (!binding || binding.keyforms.length === 0) return null;

      const liveParams = liveParamsRef.current;
      const exactIdx = findMatchingKeyformIndex(binding.paramIds, binding.keyValues, liveParams);
      let targetKfIdx: number;
      let targetPatch: Partial<ParamValues>;

      if (exactIdx !== null && exactIdx < binding.keyforms.length) {
        const entries = enumerateBindingKeyforms(binding.paramIds, binding.keyValues);
        targetKfIdx = exactIdx;
        targetPatch = entries[exactIdx]?.paramPatch ?? {};
      } else {
        const nearest = findNearestKeyformEntry(binding.paramIds, binding.keyValues, liveParams);
        targetKfIdx = nearest.flatIndex;
        targetPatch = nearest.paramPatch;
      }

      handleSnapMeshKeyform(targetBindingIndex, targetKfIdx, targetPatch);
      return { bindingIndex: targetBindingIndex, keyformIndex: targetKfIdx };
    },
    [handleBeginGestureUndo, consumeGestureUndoIfPending, handleSnapMeshKeyform]
  );

  const handleApplyMeshBrushStroke = useCallback(
    (
      partId: string,
      bindingIndex: number,
      keyformIndex: number,
      centerWorldX: number,
      centerWorldY: number,
      worldDx: number,
      worldDy: number,
      commit: boolean
    ) => {
      if (commit) {
        setDeformerTreeVersion((v) => v + 1);
        return;
      }
      const tree = deformerTreeRef.current;
      const renderer = rendererRef.current;
      if (!tree || !renderer) return;

      const meshNode = tree.artMeshes.find((m) => m.partId === partId);
      const binding = meshNode?.bindings[bindingIndex];
      const evalTree = renderer.getLatestEvalStates();
      const live = renderer.getPartLiveVertices(partId);
      if (!binding || !evalTree || !live) return;

      const cfg = brushConfigRef.current;
      const kf = binding.keyforms[keyformIndex];
      const vertCount = live.positions.length >> 1;
      let vCursor = 0;

      const toLocalDelta = (
        wx: number,
        wy: number,
        wdx: number,
        wdy: number
      ): [number, number] => {
        let lx = wx;
        let ly = wy;
        for (let i = vCursor; i < vertCount; i++) {
          if (live.positions[i * 2] === wx && live.positions[i * 2 + 1] === wy) {
            lx = live.basePositions[i * 2] + (kf?.dx?.[i] ?? 0);
            ly = live.basePositions[i * 2 + 1] + (kf?.dy?.[i] ?? 0);
            vCursor = i + 1;
            break;
          }
        }
        return worldDeltaToMeshLocalDelta(partId, lx, ly, wdx, wdy, tree, evalTree);
      };

      const changed = applyArtMeshBrushStrokeInPlace(
        binding,
        keyformIndex,
        live.positions,
        live.cols,
        live.rows,
        centerWorldX,
        centerWorldY,
        cfg.radiusPx,
        worldDx,
        worldDy,
        cfg.strength,
        cfg.mode,
        toLocalDelta
      );

      if (changed) {
        consumeGestureUndoIfPending();
        renderer.setDeformerTree(tree);
        renderer.render(liveParamsRef.current, renderOptionsRef.current);
        stageRef.current?.syncOverlay();
      }
    },
    [consumeGestureUndoIfPending]
  );

  const handleUpdateRotationKeyform = useCallback(
    (
      deformerId: string,
      bindingIndex: number,
      keyformIndex: number,
      patch: Partial<RotationKeyform>
    ) => {
      const tree = deformerTreeRef.current;
      if (!tree) return;
      const node = tree.deformers.find((d) => d.id === deformerId);
      if (!node || node.type !== 'rotation') return;
      const kf = node.bindings[bindingIndex]?.keyforms[keyformIndex];
      if (!kf) return;

      consumeGestureUndoIfPending();
      Object.assign(kf, patch);
      rendererRef.current?.setDeformerTree(tree);
      rendererRef.current?.render(liveParamsRef.current, renderOptionsRef.current);
      stageRef.current?.syncOverlay();
      setDeformerTreeVersion((v) => v + 1);
    },
    [consumeGestureUndoIfPending]
  );

  const handleDragWarpControlPoint = useCallback(
    (
      deformerId: string,
      bindingIndex: number,
      keyformIndex: number,
      cpIndex: number,
      localDx: number,
      localDy: number,
      commit: boolean
    ) => {
      const tree = deformerTreeRef.current;
      if (!tree) return;
      const node = tree.deformers.find((d) => d.id === deformerId);
      if (!node || node.type !== 'warp') return;
      const kf = node.bindings[bindingIndex]?.keyforms[keyformIndex];
      if (!kf || cpIndex < 0 || cpIndex >= kf.dx.length) return;

      if (localDx !== 0 || localDy !== 0) {
        consumeGestureUndoIfPending();
        kf.dx[cpIndex] = Math.round((kf.dx[cpIndex] + localDx) * 1000) / 1000;
        kf.dy[cpIndex] = Math.round((kf.dy[cpIndex] + localDy) * 1000) / 1000;
        rendererRef.current?.setDeformerTree(tree);
        rendererRef.current?.render(liveParamsRef.current, renderOptionsRef.current);
        stageRef.current?.syncOverlay();
      }
      if (commit) {
        setDeformerTreeVersion((v) => v + 1);
      }
    },
    [consumeGestureUndoIfPending]
  );

  const handleScaleWarpKeyform = useCallback(
    (deformerId: string, bindingIndex: number, keyformIndex: number, factor: number) => {
      const tree = deformerTreeRef.current;
      if (!tree) return;
      const node = tree.deformers.find((d) => d.id === deformerId);
      if (!node || node.type !== 'warp') return;
      const kf = node.bindings[bindingIndex]?.keyforms[keyformIndex];
      if (!kf) return;

      pushUndoSnapshot(cloneDeformerTree(tree));

      const b = node.bounds;
      const cx = b.x + b.w * 0.5;
      const cy = b.y + b.h * 0.5;
      let ptr = 0;
      for (let r = 0; r <= node.rows; r++) {
        const v = node.rows > 0 ? r / node.rows : 0;
        const ry = b.y + v * b.h;
        for (let c = 0; c <= node.cols; c++) {
          const u = node.cols > 0 ? c / node.cols : 0;
          const rx = b.x + u * b.w;
          const curX = rx + (kf.dx[ptr] ?? 0);
          const curY = ry + (kf.dy[ptr] ?? 0);
          kf.dx[ptr] = Math.round((cx + (curX - cx) * factor - rx) * 1000) / 1000;
          kf.dy[ptr] = Math.round((cy + (curY - cy) * factor - ry) * 1000) / 1000;
          ptr++;
        }
      }
      rendererRef.current?.setDeformerTree(tree);
      rendererRef.current?.render(liveParamsRef.current, renderOptionsRef.current);
      stageRef.current?.syncOverlay();
      setDeformerTreeVersion((v) => v + 1);
    },
    [pushUndoSnapshot]
  );

  const handleResetCurrentKeyform = useCallback(
    (deformerId: string, bindingIndex: number, keyformIndex: number) => {
      const tree = deformerTreeRef.current;
      if (!tree) return;
      const initTree = initialDeformerTreeRef.current;
      const node = tree.deformers.find((d) => d.id === deformerId);
      if (!node) return;
      const initNode = initTree?.deformers.find((d) => d.id === deformerId);

      if (node.type === 'rotation') {
        const dst = node.bindings[bindingIndex]?.keyforms[keyformIndex];
        if (!dst) return;
        pushUndoSnapshot(cloneDeformerTree(tree));
        const src =
          initNode?.type === 'rotation'
            ? initNode.bindings[bindingIndex]?.keyforms[keyformIndex]
            : undefined;
        if (src) {
          Object.assign(dst, { ...src });
        } else {
          Object.assign(dst, { tx: 0, ty: 0, angleDeg: 0, scaleX: 1, scaleY: 1, opacity: 1 });
        }
      } else if (node.type === 'warp') {
        const dst = node.bindings[bindingIndex]?.keyforms[keyformIndex];
        if (!dst) return;
        pushUndoSnapshot(cloneDeformerTree(tree));
        const src =
          initNode?.type === 'warp'
            ? initNode.bindings[bindingIndex]?.keyforms[keyformIndex]
            : undefined;
        if (src && src.dx.length === dst.dx.length && src.dy.length === dst.dy.length) {
          dst.dx = [...src.dx];
          dst.dy = [...src.dy];
          if (src.opacity !== undefined) dst.opacity = src.opacity;
          else delete dst.opacity;
        } else {
          dst.dx.fill(0);
          dst.dy.fill(0);
          dst.opacity = 1;
        }
      }
      rendererRef.current?.setDeformerTree(tree);
      rendererRef.current?.render(liveParamsRef.current, renderOptionsRef.current);
      stageRef.current?.syncOverlay();
      setDeformerTreeVersion((v) => v + 1);
    },
    [pushUndoSnapshot]
  );

  const handleResetAllDeformers = useCallback(() => {
    const initTree = initialDeformerTreeRef.current;
    const curTree = deformerTreeRef.current;
    if (!initTree || !curTree) return;
    pushUndoSnapshot(cloneDeformerTree(curTree));
    const restored = cloneDeformerTree(initTree);
    applyTreeSnapshot(restored, true);
  }, [pushUndoSnapshot, applyTreeSnapshot]);

  const handleMovePartDrawOrder = useCallback(
    (partId: string, direction: 'up' | 'down' | 'top' | 'bottom') => {
      const curTree = deformerTreeRef.current;
      const curManifest = manifestRef.current;
      if (!curTree || !curManifest) return;
      const nextTree = movePartDrawOrder(curTree, curManifest.parts, partId, direction);
      if (!nextTree) return;
      pushUndoSnapshot(cloneDeformerTree(curTree));
      applyTreeSnapshot(nextTree, false);
    },
    [pushUndoSnapshot, applyTreeSnapshot]
  );

  const handleReorderPartDrawOrder = useCallback(
    (sourcePartId: string, targetPartId: string, place: 'above' | 'below') => {
      const curTree = deformerTreeRef.current;
      const curManifest = manifestRef.current;
      if (!curTree || !curManifest) return;
      const nextTree = reorderPartRelativeToTarget(
        curTree,
        curManifest.parts,
        sourcePartId,
        targetPartId,
        place
      );
      if (!nextTree) return;
      pushUndoSnapshot(cloneDeformerTree(curTree));
      applyTreeSnapshot(nextTree, false);
    },
    [pushUndoSnapshot, applyTreeSnapshot]
  );

  const handleSetPartDrawOrder = useCallback(
    (partId: string, newOrder: number) => {
      const curTree = deformerTreeRef.current;
      const curManifest = manifestRef.current;
      if (!curTree || !curManifest) return;
      const nextTree = setPartDrawOrder(curTree, curManifest.parts, partId, newOrder);
      if (!nextTree) return;
      pushUndoSnapshot(cloneDeformerTree(curTree));
      applyTreeSnapshot(nextTree, false);
    },
    [pushUndoSnapshot, applyTreeSnapshot]
  );

  const handleResetLayerOrders = useCallback(() => {
    const curTree = deformerTreeRef.current;
    const curManifest = manifestRef.current;
    if (!curTree || !curManifest) return;
    const nextTree = resetAllDrawOrders(curTree, initialDeformerTreeRef.current, curManifest.parts);
    if (!nextTree) return;
    pushUndoSnapshot(cloneDeformerTree(curTree));
    applyTreeSnapshot(nextTree, false);
  }, [pushUndoSnapshot, applyTreeSnapshot]);

  const handleExportRigJson = useCallback(() => {
    if (!manifest || !deformerTreeRef.current) return;
    const orderMap = getPartDrawOrderMap(deformerTreeRef.current, manifest.parts);
    const syncedParts = manifest.parts.map((p) => ({
      ...p,
      zIndex: orderMap.get(p.id) ?? p.zIndex,
    }));
    const exported: RigManifest = {
      ...manifest,
      parts: syncedParts,
      deformerTree: deformerTreeRef.current,
    };
    const blob = new Blob([JSON.stringify(exported, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    const safeName = (manifest.modelName || 'rig').replace(/[^a-zA-Z0-9_-]+/g, '_');
    a.href = url;
    a.download = `${safeName}_rig.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }, [manifest]);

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

  const handleDeleteModel = useCallback(
    async (target: ModelEntry) => {
      const resp = await fetch(`/api/models/${encodeURIComponent(target.id)}`, {
        method: 'DELETE',
      });
      const contentType = resp.headers.get('content-type') || '';
      const payload = contentType.includes('application/json') ? await resp.json() : null;
      if (!resp.ok || !payload?.ok) {
        throw new Error(
          payload?.error ||
            (resp.status === 404
              ? '未检测到新版后端接口，请重启 npm run studio 后重试。'
              : `HTTP ${resp.status}`)
        );
      }

      const nextList: ModelEntry[] = Array.isArray(payload.models) && payload.models.length > 0
        ? payload.models
        : models.filter((m) => m.id !== target.id);
      setModels(nextList);

      if (activeRigUrl === target.rigUrl || currentModelId === target.id) {
        const fallback = nextList[0] ?? SAMPLE_MODELS[0];
        setActiveRigUrl(fallback.rigUrl);
        setCurrentModelId(fallback.id);
        if (view === 'decompose') setView('stage');
      }
    },
    [activeRigUrl, currentModelId, models, view]
  );

  const activeExprObj = useMemo(
    () => EXPRESSION_PRESETS.find((e) => e.id === activeExpr) ?? EXPRESSION_PRESETS[0],
    [activeExpr]
  );

  const activeMotionObj = useMemo(
    () =>
      motionState.activeClipId
        ? allMotions.find((m) => m.id === motionState.activeClipId) ??
          kimodoDrafts.find((d) => d.clip.id === motionState.activeClipId)?.clip ??
          null
        : null,
    [motionState.activeClipId, allMotions, kimodoDrafts]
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

  return (
    <div className="flex flex-col w-screen h-screen overflow-hidden bg-paper text-[var(--ink)] select-none">
      {/* Brief Splash Hairline Intro */}
      <div className={`splash-overlay ${splashDone ? 'is-done' : ''}`}>
        <div className="splash-line" style={{ transform: `scaleY(${splashScale})` }} />
      </div>

      {/* TOP SWISS HEADER BAR: Brand, View Navigation, Scalable Model Library & Upload CTA */}
      <header className="h-12 shrink-0 w-full border-b border-[var(--line)] bg-paper px-4 flex items-center justify-between gap-3 z-30">
        {/* Left: Brand + Primary Navigation */}
        <div className="flex items-center gap-4 min-w-0">
          <div className="flex items-baseline gap-2 shrink-0">
            <span className="text-[14px] font-bold tracking-[-0.01em] text-[var(--ink)]">NB3 / L2D</span>
            <span className="hidden xl:inline text-[11px] text-[var(--muted)]">自动拆件工作台</span>
          </div>

          <nav className="flex items-center h-12 border-l border-[var(--line)] pl-3 gap-1" aria-label="Views">
            {(
              [
                { id: 'stage', label: '实时舞台', badge: '' },
                { id: 'parts', label: '部件图鉴', badge: String(manifest?.parts.length ?? 0) },
                { id: 'decompose', label: '自动拆件', badge: 'NB3' },
              ] as const
            ).map((item) => {
              const active = view === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setView(item.id)}
                  className={`h-12 px-2.5 flex items-center gap-1.5 text-[12px] cursor-pointer transition-colors relative whitespace-nowrap ${
                    active ? 'text-[var(--ink)] font-bold' : 'text-[var(--grey)] hover:text-[var(--ink)]'
                  }`}
                >
                  <span>{item.label}</span>
                  {item.badge && <span className="num text-[10px] font-normal text-[var(--muted)]">{item.badge}</span>}
                  {active && <span className="absolute bottom-0 left-2 right-2 h-[2px] bg-[var(--ink)]" />}
                </button>
              );
            })}
          </nav>
        </div>

        {/* Center: Custom Swiss Monochrome Model Selector (with delete for auto-decomposed models) */}
        <div className="flex items-center gap-2 min-w-0">
          <ModelSelector
            models={models}
            activeRigUrl={activeRigUrl}
            onSelectModel={(m) => {
              setActiveRigUrl(m.rigUrl);
              setCurrentModelId(m.id);
              if (view === 'decompose') setView('stage');
            }}
            onDeleteModel={handleDeleteModel}
            onOpenDecompose={() => setView('decompose')}
          />
          {activeModel?.zipUrl && (
            <a
              href={activeModel.zipUrl}
              className="hidden lg:inline-flex h-8 px-2.5 border border-[var(--line)] text-[11px] text-[var(--ink)] hover:border-[var(--ink)] items-center whitespace-nowrap transition-colors"
            >
              ZIP
            </a>
          )}
        </div>

        {/* Right: Tracking Mode + Primary Upload CTA + FPS */}
        <div className="flex items-center gap-2.5 shrink-0">
          <div className="hidden sm:grid grid-cols-3 border border-[var(--line)]">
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
                  if (id !== 'manual') pinnedManualParamsRef.current = {};
                  setMode(id);
                  if (view !== 'stage') setView('stage');
                }}
                className={`h-8 px-2.5 text-[11px] cursor-pointer transition-colors ${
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

          <button
            onClick={() => setView('decompose')}
            className={`h-8 px-3 text-[12px] font-medium cursor-pointer transition-opacity flex items-center gap-1 whitespace-nowrap ${
              view === 'decompose'
                ? 'bg-[var(--soft)] text-[var(--ink)] border border-[var(--ink)]'
                : 'bg-[var(--ink)] text-white hover:opacity-85'
            }`}
          >
            <span>+</span>
            <span>上传立绘拆件</span>
          </button>

          <span className="hidden xl:inline num text-[11px] text-[var(--muted)] w-12 text-right">{fps} FPS</span>
        </div>
      </header>

      {/* BODY WORKSPACE: Left Expression Dock + Center Stage + Right Inspector */}
      <div className="flex flex-1 min-h-0 w-full overflow-hidden">
        {/* LEFT EXPRESSION & FORM PANEL (Palette + Expressions + AIUEO + Explode) */}
        {view === 'stage' && leftPanelOpen && (
          <aside className="hidden md:flex flex-col w-[292px] shrink-0 h-full border-r border-[var(--line)] bg-paper z-20">
            <div className="h-10 px-5 border-b border-[var(--line)] flex items-center justify-between shrink-0">
              <span className="text-[12px] font-bold text-[var(--ink)]">表情与形态</span>
              <button
                onClick={() => setLeftPanelOpen(false)}
                className="text-[11px] text-[var(--grey)] hover:text-[var(--ink)] cursor-pointer"
                title="收起表情栏"
              >
                ← 收起
              </button>
            </div>

            <div className="flex-1 overflow-y-auto p-5 space-y-6">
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

              {/* Built-in & Imported Cubism / AI Motions + Sequence Queue */}
              <MotionPanel
                motions={allMotions}
                playback={motionState}
                draftQueue={draftQueue}
                onPlaySingle={handlePlayMotion}
                onPlayQueue={handlePlayQueue}
                onPlayDefaultCombo={handlePlayDefaultCombo}
                onToggleLoop={handleToggleMotionLoop}
                onStop={handleStopMotion}
                onAddToQueue={handleAddToQueue}
                onRemoveFromQueue={handleRemoveFromQueue}
                onClearQueue={handleClearQueue}
                onImportMotionFiles={handleImportMotionFiles}
                onLoadAiSample={handleLoadAiSample}
                kimodoHealth={kimodoHealth}
                kimodoGenerating={kimodoGenerating}
                kimodoMetrics={kimodoMetrics}
                kimodoDraftCount={kimodoDrafts.length}
                kimodoDraftRailOpen={kimodoDraftRailOpen}
                onToggleKimodoDraftRail={() => setKimodoDraftRailOpen((v) => !v)}
                onRemoveCustomMotion={handleRemoveCustomMotion}
                onRefreshKimodoHealth={refreshKimodoHealth}
                onGenerateKimodo={handleGenerateKimodo}
              />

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
          </aside>
        )}

        {/* KIMODO STAGING RAIL (Directly to the right of the left panel / Kimodo generator) */}
        {view === 'stage' && leftPanelOpen && kimodoDraftRailOpen && (
          <KimodoDraftRail
            drafts={kimodoDrafts}
            playback={motionState}
            generating={kimodoGenerating}
            onPreview={handlePlayMotion}
            onPromote={handlePromoteKimodoDraft}
            onDelete={handleDeleteKimodoDraft}
            onClearAll={handleClearKimodoDrafts}
            onClose={() => setKimodoDraftRailOpen(false)}
          />
        )}

        {/* CENTER WORKSPACE (Flex-1 — Guaranteed zero overlap with left/right sidebars!) */}
        <main className="flex-1 min-w-0 h-full relative overflow-hidden">
        {/* Persistent WebGL2 Stage Canvas */}
        <div
          className={`absolute inset-0 ${bgClass} transition-opacity duration-300 ${
            view === 'stage' ? 'opacity-100 pointer-events-auto' : 'opacity-0 pointer-events-none'
          }`}
        >
          <Live2DStage
            ref={stageRef}
            canvasRef={canvasRef}
            rendererRef={rendererRef}
            deformerTreeRef={deformerTreeRef}
            liveParamsRef={liveParamsRef}
            renderOptions={renderOptions}
            isDarkCanvas={isDarkCanvas}
            selection={selection}
            selectedBindingIndex={selectedBindingIndex}
            selectedMeshBindingIndex={selectedMeshBindingIndex}
            selectedMeshKeyformIndex={selectedMeshKeyformIndex}
            brushConfig={brushConfig}
            showDeformerOverlay={inspectorTab === 'deformers' && showDeformerOverlay}
            treeVersion={deformerTreeVersion}
            onPanChange={(panX, panY) => setRenderOptions((o) => ({ ...o, panX, panY }))}
            onZoomDelta={(delta) =>
              setRenderOptions((o) => ({
                ...o,
                zoom: Math.max(0.45, Math.min(2.6, o.zoom + delta)),
              }))
            }
            onResetView={() =>
              setRenderOptions((o) => ({ ...o, zoom: 0.94, panX: 0, panY: 0, explode: 0 }))
            }
            onSnapKeyform={handleSnapKeyform}
            onBeginGestureUndo={handleBeginGestureUndo}
            onEndGestureUndo={handleEndGestureUndo}
            onDragWarpControlPoint={handleDragWarpControlPoint}
            onPrepareMeshBrushStroke={handlePrepareMeshBrushStroke}
            onApplyMeshBrushStroke={handleApplyMeshBrushStroke}
          />

          {/* Top-Left Minimal Sliding Title + Left Panel Re-open Button */}
          <div className="absolute top-5 left-5 z-10 flex items-start gap-3">
            {!leftPanelOpen && (
              <button
                onClick={() => setLeftPanelOpen(true)}
                className="h-8 px-3 bg-paper border border-[var(--line)] hover:border-[var(--ink)] text-[12px] text-[var(--ink)] cursor-pointer transition-colors"
              >
                表情栏 →
              </button>
            )}
            <div className="pointer-events-none">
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
                  key={`expr-${activeExprObj.id}-${soloPartId}-${motionState.playing ? motionState.activeClipId : ''}`}
                  className="title-slide text-[11px] text-[var(--grey)] num"
                >
                  {soloPartId
                    ? `独显部件: ${soloPartId}`
                    : motionState.playing && activeMotionObj
                      ? `动作: ${activeMotionObj.nameZh} · ${manifest?.parts.length ?? 0} 个部件`
                      : `${activeExprObj.nameZh} · ${manifest?.parts.length ?? 0} 个部件`}
                </p>
              </div>
            </div>
          </div>

          {/* Top-Right Inspector Toggle & Solo Exit */}
          <div className="absolute top-5 right-5 z-10 flex items-center gap-2">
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

          {/* Bottom-Center Ergonomic Zoom & Canvas Utility Bar */}
          <div className="absolute bottom-5 left-1/2 -translate-x-1/2 z-10 flex items-center whitespace-nowrap bg-paper border border-[var(--line)] text-[12px] text-[var(--ink)]">
            <button
              onClick={() => setRenderOptions((o) => ({ ...o, zoom: Math.max(0.45, o.zoom - 0.12) }))}
              className="w-8 h-8 shrink-0 hover:bg-[var(--soft)] cursor-pointer border-r border-[var(--line)]"
              title="缩小"
            >
              −
            </button>
            <span className="px-2.5 num text-[11px] text-[var(--grey)] shrink-0">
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
              className="px-2.5 h-8 shrink-0 hover:bg-[var(--soft)] cursor-pointer border-l border-[var(--line)] text-[11px] text-[var(--grey)] hover:text-[var(--ink)]"
            >
              适配
            </button>
            <button
              onClick={() => setRenderOptions((o) => ({ ...o, showMeshWireframe: !o.showMeshWireframe }))}
              className={`px-2.5 h-8 shrink-0 cursor-pointer border-l border-[var(--line)] text-[11px] transition-colors ${
                renderOptions.showMeshWireframe
                  ? 'bg-[var(--ink)] text-white'
                  : 'text-[var(--grey)] hover:text-[var(--ink)] hover:bg-[var(--soft)]'
              }`}
            >
              网格
            </button>
            <button
              onClick={() => {
                const order: RenderOptions['backgroundStyle'][] = ['paper', 'soft', 'grid', 'dark'];
                setRenderOptions((o) => ({
                  ...o,
                  backgroundStyle: order[(order.indexOf(o.backgroundStyle) + 1) % order.length],
                }));
              }}
              className="px-2.5 h-8 shrink-0 hover:bg-[var(--soft)] cursor-pointer border-l border-[var(--line)] text-[11px] text-[var(--grey)] hover:text-[var(--ink)]"
            >
              {renderOptions.backgroundStyle === 'paper'
                ? '纯白'
                : renderOptions.backgroundStyle === 'soft'
                  ? '浅灰'
                  : renderOptions.backgroundStyle === 'grid'
                    ? '透明'
                    : '暗色'}
            </button>
            <button
              onClick={handleSnapshot}
              className="px-2.5 h-8 shrink-0 hover:bg-[var(--soft)] cursor-pointer border-l border-[var(--line)] text-[11px] text-[var(--grey)] hover:text-[var(--ink)]"
            >
              快照
            </button>
            <button
              onClick={handleReset}
              className="px-2.5 h-8 shrink-0 hover:bg-[var(--soft)] cursor-pointer border-l border-[var(--line)] text-[11px] text-[var(--grey)] hover:text-[var(--ink)]"
            >
              重置
            </button>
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
                setCurrentModelId(entry.id);
                setActiveRigUrl(entry.rigUrl);
              }}
            />
          </div>
        )}
      </main>

      {/* RIGHT INSPECTOR PANEL (Params / Layers / Physics / Deformers — mirrors Left Expression Panel) */}
      {view === 'stage' && inspectorOpen && (
        <aside className="hidden md:flex flex-col w-[292px] shrink-0 h-full border-l border-[var(--line)] bg-paper z-20">
          {/* 4 Clear Tabs */}
          <div className="grid grid-cols-4 border-b border-[var(--line)] shrink-0">
            {(
              [
                { id: 'params', label: '参数' },
                { id: 'layers', label: '图层' },
                { id: 'physics', label: '物理' },
                { id: 'deformers', label: '变形器' },
              ] as const
            ).map(({ id, label }) => {
              const active = inspectorTab === id;
              return (
                <button
                  key={id}
                  onClick={() => {
                    setInspectorTab(id);
                    if (id === 'deformers' && !hasAutoOpenedOverlayRef.current) {
                      hasAutoOpenedOverlayRef.current = true;
                      setShowDeformerOverlay(true);
                    }
                  }}
                  className={`h-10 text-[12px] cursor-pointer relative transition-colors ${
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

          {/* TAB 1: PARAMS */}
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

          {/* TAB 3: LAYERS (Drag-and-drop Z-Order + Up/Down + Exact Z + Solo + Show/Hide + Save) */}
          {inspectorTab === 'layers' && (
            <LayersPanel
              tree={deformerTree}
              parts={manifest?.parts ?? []}
              treeVersion={deformerTreeVersion}
              partStates={partStates}
              soloPartId={soloPartId}
              canUndo={canUndo}
              canRedo={canRedo}
              isDirty={isDeformerDirty}
              saveStatus={saveStatus}
              saveMessage={saveMessage}
              onToggleSolo={(partId) => setSoloPartId(soloPartId === partId ? null : partId)}
              onToggleVisible={(partId) => {
                setSoloPartId(null);
                setPartStates((prev) => {
                  const st = prev[partId] ?? { visible: true, opacity: 1 };
                  return { ...prev, [partId]: { ...st, visible: !st.visible } };
                });
              }}
              onShowAll={() => {
                setSoloPartId(null);
                if (!manifest) return;
                const allOn: Record<string, { visible: boolean; opacity: number }> = {};
                for (const p of manifest.parts) allOn[p.id] = { visible: true, opacity: 1 };
                setPartStates(allOn);
              }}
              onExitSolo={() => setSoloPartId(null)}
              onMoveLayer={handleMovePartDrawOrder}
              onReorderLayer={handleReorderPartDrawOrder}
              onSetLayerOrder={handleSetPartDrawOrder}
              onResetLayerOrders={handleResetLayerOrders}
              onUndo={handleUndo}
              onRedo={handleRedo}
              onSaveToDisk={handleSaveDeformerTreeToDisk}
              onPeekEnter={(part, x, y) => setPeekLayer({ part, x, y })}
              onPeekMove={(x, y) => {
                if (peekLayer.part) setPeekLayer((s) => ({ ...s, x, y }));
              }}
              onPeekLeave={() => setPeekLayer((s) => ({ ...s, part: null }))}
            />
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

          {/* TAB 4: DEFORMERS (Hierarchy Browser + Live Keyform & ArtMesh Sculpt Editor) */}
          {inspectorTab === 'deformers' && (
            <DeformerPanel
              tree={deformerTree}
              parts={manifest?.parts ?? []}
              params={params}
              selection={selection}
              selectedBindingIndex={selectedBindingIndex}
              selectedKeyformIndex={selectedKeyformIndex}
              selectedMeshBindingIndex={selectedMeshBindingIndex}
              selectedMeshKeyformIndex={selectedMeshKeyformIndex}
              brushConfig={brushConfig}
              showOverlay={showDeformerOverlay}
              treeVersion={deformerTreeVersion}
              canUndo={canUndo}
              canRedo={canRedo}
              undoCount={undoCount}
              redoCount={redoCount}
              isDeformerDirty={isDeformerDirty}
              saveStatus={saveStatus}
              saveMessage={saveMessage}
              onDismissSaveMessage={() => {
                setSaveStatus('idle');
                setSaveMessage('');
              }}
              onUndo={handleUndo}
              onRedo={handleRedo}
              onSaveToDisk={handleSaveDeformerTreeToDisk}
              onSelect={handleSelectNode}
              onSelectBinding={handleSelectBinding}
              onSelectKeyform={handleSnapKeyform}
              onSelectMeshBinding={handleSelectMeshBinding}
              onSelectMeshKeyform={handleSnapMeshKeyform}
              onEnsureMeshSculptBinding={handleEnsureMeshSculptBinding}
              onResetMeshKeyform={handleResetMeshKeyform}
              onBrushConfigChange={(patch) => setBrushConfig((prev) => ({ ...prev, ...patch }))}
              onToggleOverlay={() => setShowDeformerOverlay((v) => !v)}
              onCreateDeformer={handleCreateDeformer}
              onDeleteDeformer={handleDeleteDeformer}
              onReparentDeformer={handleReparentDeformer}
              onReparentArtMesh={handleReparentArtMesh}
              onMoveArtMeshDrawOrder={handleMovePartDrawOrder}
              onSetArtMeshDrawOrder={handleSetPartDrawOrder}
              onAddDeformerBinding={handleAddDeformerBinding}
              onRemoveDeformerBinding={handleRemoveDeformerBinding}
              onBeginGestureUndo={handleBeginGestureUndo}
              onEndGestureUndo={handleEndGestureUndo}
              onUpdateRotationKeyform={handleUpdateRotationKeyform}
              onScaleWarpKeyform={handleScaleWarpKeyform}
              onResetCurrentKeyform={handleResetCurrentKeyform}
              onResetAllDeformers={handleResetAllDeformers}
              onExportRigJson={handleExportRigJson}
            />
          )}
        </aside>
      )}
      </div>

      {/* Floating Hover .peek Preview for Right Layers Tab */}
      <div
        className={`ed-peek ${peekLayer.part ? 'is-visible' : ''}`}
        style={{
          transform: `translate3d(${Math.max(
            20,
            Math.min(window.innerWidth - 472, peekLayer.x - 190)
          )}px, ${Math.min(
            window.innerHeight - 190,
            Math.max(56, peekLayer.y - 82)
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
