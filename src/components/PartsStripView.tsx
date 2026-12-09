import { useEffect, useMemo, useRef, useState } from 'react';
import type { Live2DPartMeta } from '../types/live2d';

interface Props {
  parts: Live2DPartMeta[];
  modelName: string;
  zipUrl?: string;
  onBackToStage: () => void;
}

const GROUPS = [
  { id: 'all', label: '全部' },
  { id: 'hair', label: '头发' },
  { id: 'head', label: '头部' },
  { id: 'face', label: '五官' },
  { id: 'body', label: '躯干服饰' },
  { id: 'accessory', label: '配饰挂件' },
] as const;

function smoothstep(a: number): number {
  const c = Math.max(0, Math.min(1, a));
  return c * c * (3 - 2 * c);
}

export function PartsStripView({ parts, modelName, zipUrl, onBackToStage }: Props) {
  const [group, setGroup] = useState<string>('all');
  const [query, setQuery] = useState('');
  const [subMode, setSubMode] = useState<'grid' | 'strip' | 'index'>('grid');
  const [selected, setSelected] = useState<Live2DPartMeta | null>(null);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return parts.filter((p) => {
      if (group !== 'all' && p.group !== group) return false;
      if (!q) return true;
      return p.nameZh.toLowerCase().includes(q) || p.id.toLowerCase().includes(q) || p.name.toLowerCase().includes(q);
    });
  }, [parts, group, query]);

  // Folded horizontal accordion state (cheolhwi.space physics, zero intrusive center line)
  const containerRef = useRef<HTMLDivElement | null>(null);
  const itemRefs = useRef<(HTMLDivElement | null)[]>([]);
  const stripStateRef = useRef({
    s: 0,
    target: 0,
    dragging: false,
    dragStartX: 0,
    dragLastX: 0,
    dragLastT: 0,
    dragV: 0,
    snapTimer: 0 as number | ReturnType<typeof setTimeout>,
  });
  const [activeIdx, setActiveIdx] = useState(0);
  const activePart = filtered[activeIdx] ?? null;

  // Hover .peek preview for Index mode
  const [peekState, setPeekState] = useState<{ part: Live2DPartMeta | null; x: number; y: number }>({
    part: null,
    x: 0,
    y: 0,
  });

  useEffect(() => {
    stripStateRef.current.s = 0;
    stripStateRef.current.target = 0;
    setActiveIdx(0);
  }, [group, query]);

  useEffect(() => {
    if (subMode !== 'strip') return;
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const st = stripStateRef.current;

    let rafId = 0;
    let lastT = performance.now();
    let prevActive = Math.round(st.s);

    const layout = (now: number) => {
      const dt = Math.min(48, Math.max(1, now - lastT));
      lastT = now;

      const k = reduced ? 1 : 1 - Math.pow(1 - 0.11, dt / 16.67);
      const maxIdx = Math.max(0, filtered.length - 1);
      st.target = Math.max(0, Math.min(maxIdx, st.target));
      st.s += (st.target - st.s) * k;

      const rounded = Math.max(0, Math.min(maxIdx, Math.round(st.s)));
      if (rounded !== prevActive) {
        prevActive = rounded;
        setActiveIdx(rounded);
      }

      const vw = containerRef.current?.clientWidth || 900;
      const vh = containerRef.current?.clientHeight || 600;
      const centerX = vw * 0.5;
      const cardH = Math.min(vh * 0.56, 360);
      const sliver = Math.max(46, Math.min(72, vw * 0.055));
      const baseGap = 8;
      const flankGap = Math.max(28, Math.min(64, vw * 0.045));

      const n = filtered.length;
      const widths = new Array<number>(n);
      const gaps = new Array<number>(n);
      for (let i = 0; i < n; i++) {
        const part = filtered[i];
        const a = smoothstep(Math.max(0, 1 - Math.abs(i - st.s)));
        const aspect = Math.max(0.55, Math.min(1.4, part.bounds.w / Math.max(1, part.bounds.h)));
        const fullW = Math.max(170, Math.min(320, cardH * aspect));
        widths[i] = sliver + (fullW - sliver) * a;
        gaps[i] = baseGap + (flankGap - baseGap) * a;
      }

      const xs = new Array<number>(n);
      let cursor = 0;
      for (let i = 0; i < n; i++) {
        xs[i] = cursor;
        cursor += widths[i] + Math.max(gaps[i], i + 1 < n ? gaps[i + 1] : baseGap);
      }

      const i0 = Math.max(0, Math.min(n - 1, Math.floor(st.s)));
      const i1 = Math.max(0, Math.min(n - 1, Math.ceil(st.s)));
      const frac = st.s - i0;
      const c0 = n > 0 ? xs[i0] + widths[i0] * 0.5 : 0;
      const c1 = n > 0 ? xs[i1] + widths[i1] * 0.5 : 0;
      const activeCenter = c0 + (c1 - c0) * frac;
      const shiftX = centerX - activeCenter;

      for (let i = 0; i < n; i++) {
        const el = itemRefs.current[i];
        if (!el) continue;
        el.style.transform = `translate3d(${(xs[i] + shiftX).toFixed(1)}px, 0, 0)`;
        el.style.width = `${widths[i].toFixed(1)}px`;
        el.style.height = `${cardH.toFixed(1)}px`;
      }

      rafId = requestAnimationFrame(layout);
    };

    rafId = requestAnimationFrame(layout);
    return () => cancelAnimationFrame(rafId);
  }, [filtered, subMode]);

  const scheduleSnap = () => {
    clearTimeout(stripStateRef.current.snapTimer);
    stripStateRef.current.snapTimer = setTimeout(() => {
      stripStateRef.current.target = Math.round(stripStateRef.current.target);
    }, 150);
  };

  const downloadPart = (part: Live2DPartMeta) => {
    const a = document.createElement('a');
    a.href = part.src;
    a.download = `${part.id}.png`;
    a.click();
  };

  return (
    <div className="flex flex-col w-full h-full bg-paper view-enter overflow-hidden">
      {/* Top Action & Filter Header */}
      <header className="shrink-0 px-6 py-4 border-b border-[var(--line)] flex flex-wrap items-center justify-between gap-4 bg-paper">
        <div className="flex items-center gap-4 min-w-0">
          <div>
            <h2 className="text-[14px] font-bold text-[var(--ink)] truncate">
              {modelName} · 部件图鉴
            </h2>
            <p className="text-[11px] text-[var(--grey)] num mt-0.5">
              共 {parts.length} 个独立 RGBA 部件 · 当前筛选 {filtered.length} 个
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          {/* Search */}
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="搜索部件名或 ID..."
            className="w-44 h-8 px-2.5 text-[12px] bg-[var(--soft)] border border-[var(--line)] focus:border-[var(--ink)] focus:bg-paper focus:outline-none transition-colors"
          />

          {/* View Mode Segmented Switch */}
          <div className="inline-flex border border-[var(--line)] h-8">
            {(
              [
                { id: 'grid', label: '网格' },
                { id: 'strip', label: '长卷' },
                { id: 'index', label: '目录' },
              ] as const
            ).map(({ id, label }, idx) => (
              <button
                key={id}
                onClick={() => setSubMode(id)}
                className={`px-3 text-[12px] cursor-pointer transition-colors ${
                  idx > 0 ? 'border-l border-[var(--line)]' : ''
                } ${
                  subMode === id
                    ? 'bg-[var(--ink)] text-white font-medium'
                    : 'bg-paper text-[var(--grey)] hover:text-[var(--ink)] hover:bg-[var(--soft)]'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          {zipUrl && (
            <a
              href={zipUrl}
              className="inline-flex items-center h-8 px-3.5 bg-[var(--ink)] text-white text-[12px] font-medium hover:opacity-85 transition-opacity"
            >
              下载全部 ZIP
            </a>
          )}

          <button
            onClick={onBackToStage}
            className="h-8 px-3 border border-[var(--line)] text-[12px] text-[var(--ink)] hover:border-[var(--ink)] cursor-pointer transition-colors"
          >
            返回舞台
          </button>
        </div>
      </header>

      {/* Group Filter Bar */}
      <div className="shrink-0 px-6 py-2.5 border-b border-[var(--line)] flex flex-wrap items-center gap-1.5 bg-[var(--soft)]/50">
        {GROUPS.map((g) => {
          const cnt = g.id === 'all' ? parts.length : parts.filter((p) => p.group === g.id).length;
          const active = group === g.id;
          return (
            <button
              key={g.id}
              onClick={() => setGroup(g.id)}
              className={`px-3 py-1 text-[12px] border cursor-pointer transition-colors inline-flex items-baseline gap-1.5 ${
                active
                  ? 'border-[var(--ink)] bg-[var(--ink)] text-white font-medium'
                  : 'border-transparent text-[var(--grey)] hover:text-[var(--ink)] hover:bg-[var(--soft-hover)]'
              }`}
            >
              <span>{g.label}</span>
              <span className="num text-[10px] opacity-75">{cnt}</span>
            </button>
          );
        })}
      </div>

      {/* Main Content Area + Optional Right Detail Drawer */}
      <div className="flex-1 flex min-h-0 overflow-hidden">
        <div className="flex-1 min-w-0 h-full overflow-hidden relative">
          {/* MODE 1: GRID (Fastest, most user-friendly overview of all 43 parts) */}
          {subMode === 'grid' && (
            <div className="w-full h-full overflow-y-auto p-6">
              {filtered.length === 0 ? (
                <div className="py-20 text-center text-[var(--grey)] text-[13px]">没有匹配的部件</div>
              ) : (
                <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 xl:grid-cols-5 gap-3.5">
                  {filtered.map((p) => {
                    const isSel = selected?.id === p.id;
                    return (
                      <button
                        key={p.id}
                        onClick={() => setSelected(p)}
                        className={`group flex flex-col border text-left transition-colors cursor-pointer bg-paper ${
                          isSel
                            ? 'border-[var(--ink)]'
                            : 'border-[var(--line)] hover:border-[var(--ink)]'
                        }`}
                      >
                        <div className="relative h-32 w-full bg-checker-light flex items-center justify-center p-3 border-b border-[var(--line)]">
                          <img
                            src={p.src}
                            alt={p.nameZh}
                            loading="lazy"
                            className="max-h-full max-w-full object-contain transition-transform duration-300 group-hover:scale-105"
                          />
                          <span className="absolute top-1.5 left-1.5 px-1.5 py-0.5 bg-paper/90 border border-[var(--line)] text-[10px] num text-[var(--grey)]">
                            z{String(p.zIndex).padStart(2, '0')}
                          </span>
                          {p.clipBy && (
                            <span className="absolute top-1.5 right-1.5 px-1.5 py-0.5 bg-[var(--ink)] text-white text-[9px]">
                              蒙版
                            </span>
                          )}
                        </div>
                        <div className="p-2.5">
                          <div className="text-[12px] font-medium text-[var(--ink)] truncate">{p.nameZh}</div>
                          <div className="text-[11px] text-[var(--grey)] num truncate mt-0.5">
                            {p.id} · {p.bounds.w}×{p.bounds.h}
                          </div>
                        </div>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>
          )}

          {/* MODE 2: STRIP (cheolhwi.space folded horizontal accordion) */}
          {subMode === 'strip' && (
            <div className="w-full h-full flex flex-col overflow-hidden">
              <div
                ref={containerRef}
                className="flex-1 relative overflow-hidden cursor-grab active:cursor-grabbing"
                onWheel={(e) => {
                  const delta = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY;
                  stripStateRef.current.target += delta * 0.0042;
                  scheduleSnap();
                }}
                onPointerDown={(e) => {
                  const st = stripStateRef.current;
                  st.dragging = true;
                  st.dragStartX = e.clientX;
                  st.dragLastX = e.clientX;
                  st.dragLastT = performance.now();
                  st.dragV = 0;
                  clearTimeout(st.snapTimer);
                }}
                onPointerMove={(e) => {
                  const st = stripStateRef.current;
                  if (!st.dragging) return;
                  const now = performance.now();
                  const dx = e.clientX - st.dragLastX;
                  const dt = Math.max(1, now - st.dragLastT);
                  st.dragV = dx / dt;
                  st.dragLastX = e.clientX;
                  st.dragLastT = now;
                  st.target -= dx * 0.0068;
                }}
                onPointerUp={() => {
                  const st = stripStateRef.current;
                  if (!st.dragging) return;
                  st.dragging = false;
                  st.target = Math.round(st.target - st.dragV * 1.1);
                }}
              >
                <div className="absolute left-0 right-0 top-[14%]">
                  {filtered.map((p, idx) => {
                    const isActive = idx === activeIdx;
                    return (
                      <div
                        key={p.id}
                        ref={(el) => {
                          itemRefs.current[idx] = el;
                        }}
                        onClick={() => {
                          if (Math.abs(stripStateRef.current.dragLastX - stripStateRef.current.dragStartX) > 8) return;
                          if (isActive) setSelected(p);
                          else stripStateRef.current.target = idx;
                        }}
                        className={`absolute top-0 left-0 bg-checker-light border flex items-center justify-center p-4 cursor-pointer transition-colors ${
                          isActive ? 'border-[var(--ink)]' : 'border-[var(--line)] hover:opacity-85'
                        }`}
                      >
                        <img
                          src={p.src}
                          alt={p.nameZh}
                          draggable={false}
                          className="max-w-full max-h-full object-contain pointer-events-none select-none"
                        />
                        <span className="absolute bottom-2 left-2 px-1.5 py-0.5 bg-paper/90 border border-[var(--line)] text-[10px] num text-[var(--grey)]">
                          {String(p.zIndex).padStart(2, '0')}
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Clean bottom control bar for Strip mode */}
              {activePart && (
                <div className="shrink-0 px-6 py-3.5 border-t border-[var(--line)] bg-paper flex flex-wrap items-center justify-between gap-4">
                  <div className="flex items-center gap-4">
                    <button
                      onClick={() => (stripStateRef.current.target = Math.max(0, activeIdx - 1))}
                      disabled={activeIdx <= 0}
                      className="h-8 px-3 border border-[var(--line)] text-[12px] hover:border-[var(--ink)] disabled:opacity-35 cursor-pointer"
                    >
                      ← 上一个
                    </button>
                    <span className="num text-[12px] font-bold">
                      {String(activeIdx + 1).padStart(2, '0')} / {String(filtered.length).padStart(2, '0')}
                    </span>
                    <button
                      onClick={() =>
                        (stripStateRef.current.target = Math.min(filtered.length - 1, activeIdx + 1))
                      }
                      disabled={activeIdx >= filtered.length - 1}
                      className="h-8 px-3 border border-[var(--line)] text-[12px] hover:border-[var(--ink)] disabled:opacity-35 cursor-pointer"
                    >
                      下一个 →
                    </button>
                  </div>

                  <div className="text-[12px] text-[var(--grey)]">
                    <strong className="text-[var(--ink)] mr-2">{activePart.nameZh}</strong>
                    <span className="num">
                      {activePart.id} · {activePart.bounds.w}×{activePart.bounds.h}px · 网格 {activePart.meshCols}×{activePart.meshRows}
                    </span>
                  </div>

                  <div className="flex items-center gap-2">
                    <button
                      onClick={() => setSelected(activePart)}
                      className="h-8 px-3 border border-[var(--line)] text-[12px] hover:border-[var(--ink)] cursor-pointer"
                    >
                      查看详情
                    </button>
                    <button
                      onClick={() => downloadPart(activePart)}
                      className="h-8 px-3.5 bg-[var(--ink)] text-white text-[12px] font-medium hover:opacity-85 cursor-pointer"
                    >
                      下载 PNG
                    </button>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* MODE 3: INDEX (2-Column Swiss Table with floating .peek hover preview) */}
          {subMode === 'index' && (
            <div
              className="w-full h-full overflow-y-auto p-6"
              onMouseMove={(e) => {
                if (peekState.part) setPeekState((s) => ({ ...s, x: e.clientX, y: e.clientY }));
              }}
            >
              <div className="grid grid-cols-1 lg:grid-cols-2 border-t border-[var(--line)]">
                {filtered.map((p, idx) => (
                  <button
                    key={p.id}
                    onClick={() => setSelected(p)}
                    onMouseEnter={(e) => setPeekState({ part: p, x: e.clientX, y: e.clientY })}
                    onMouseLeave={() => setPeekState((s) => ({ ...s, part: null }))}
                    className={`flex items-center justify-between py-2.5 px-3 border-b border-[var(--line)] text-[12px] hover:bg-[var(--soft)] transition-colors cursor-pointer text-left ${
                      idx % 2 === 0 ? 'lg:border-r lg:border-[var(--line)]' : ''
                    } ${selected?.id === p.id ? 'bg-[var(--soft)] font-bold' : ''}`}
                  >
                    <span className="flex items-center gap-3 min-w-0">
                      <span className="num text-[11px] text-[var(--grey)] w-6 shrink-0">
                        z{String(p.zIndex).padStart(2, '0')}
                      </span>
                      <span className="text-[var(--ink)] truncate">{p.nameZh}</span>
                      <span className="text-[11px] text-[var(--grey)] truncate">{p.id}</span>
                    </span>
                    <span className="num text-[11px] text-[var(--grey)] shrink-0 ml-3">
                      {p.bounds.w}×{p.bounds.h}
                    </span>
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Clean Side Detail Drawer when a part is selected */}
        {selected && (
          <aside className="w-[300px] shrink-0 border-l border-[var(--line)] bg-paper flex flex-col overflow-y-auto p-5">
            <div className="flex items-start justify-between gap-2 pb-3 border-b border-[var(--line)]">
              <div className="min-w-0">
                <div className="text-[14px] font-bold text-[var(--ink)] truncate">{selected.nameZh}</div>
                <div className="text-[11px] text-[var(--grey)] num mt-0.5">{selected.id}</div>
              </div>
              <button
                onClick={() => setSelected(null)}
                className="px-2 py-0.5 border border-[var(--line)] text-[11px] text-[var(--grey)] hover:text-[var(--ink)] hover:border-[var(--ink)] cursor-pointer"
              >
                关闭
              </button>
            </div>

            <div className="my-4 h-56 w-full bg-checker-light border border-[var(--line)] flex items-center justify-center p-4">
              <img
                src={selected.src}
                alt={selected.nameZh}
                className="max-h-full max-w-full object-contain"
              />
            </div>

            <div className="grid grid-cols-2 border-t border-[var(--line)] text-[11px]">
              {[
                ['层级 zIndex', String(selected.zIndex)],
                ['分组', selected.group],
                ['像素尺寸', `${selected.bounds.w} × ${selected.bounds.h}`],
                ['画布坐标', `(${selected.bounds.x}, ${selected.bounds.y})`],
                ['ArtMesh 网格', `${selected.meshCols} × ${selected.meshRows}`],
                ['裁剪蒙版', selected.clipBy ?? '无'],
              ].map(([k, v], i) => (
                <div
                  key={k}
                  className={`py-2.5 px-2 border-b border-[var(--line)] ${
                    i % 2 === 0 ? 'border-r border-[var(--line)]' : ''
                  }`}
                >
                  <div className="text-[var(--grey)] mb-1">{k}</div>
                  <div className="text-[var(--ink)] num font-medium truncate">{v}</div>
                </div>
              ))}
            </div>

            <button
              onClick={() => downloadPart(selected)}
              className="mt-5 w-full h-9 bg-[var(--ink)] text-white text-[12px] font-medium hover:opacity-85 cursor-pointer transition-opacity"
            >
              下载该部件 PNG
            </button>
          </aside>
        )}
      </div>

      {/* Hover .peek Preview for Index table */}
      <div
        className={`ed-peek ${peekState.part ? 'is-visible' : ''}`}
        style={{
          transform: `translate3d(${Math.min(window.innerWidth - 188, peekState.x + 20)}px, ${Math.min(
            window.innerHeight - 188,
            Math.max(20, peekState.y - 82)
          )}px, 0)`,
        }}
      >
        {peekState.part && (
          <>
            <div className="flex-1 bg-checker-light flex items-center justify-center p-3 overflow-hidden">
              <img src={peekState.part.src} alt={peekState.part.nameZh} className="max-w-full max-h-full object-contain" />
            </div>
            <div className="px-2 py-1 border-t border-[var(--line)] text-[10px] text-[var(--ink)] truncate">
              {peekState.part.nameZh}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
