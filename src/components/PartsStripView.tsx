import { useEffect, useMemo, useRef, useState } from 'react';
import type { Live2DPartMeta } from '../types/live2d';

interface Props {
  parts: Live2DPartMeta[];
  modelName: string;
  onActiveChange?: (index: number, total: number, part: Live2DPartMeta | null) => void;
  onBackToStage: () => void;
}

const GROUPS = [
  { id: 'all', label: 'All' },
  { id: 'hair', label: 'Hair' },
  { id: 'head', label: 'Head' },
  { id: 'face', label: 'Face' },
  { id: 'body', label: 'Body' },
  { id: 'accessory', label: 'Accessory' },
] as const;

function smoothstep(a: number): number {
  const c = Math.max(0, Math.min(1, a));
  return c * c * (3 - 2 * c);
}

export function PartsStripView({ parts, modelName, onActiveChange, onBackToStage }: Props) {
  const [group, setGroup] = useState<string>('all');
  const [subMode, setSubMode] = useState<'strip' | 'index'>('strip');
  const [swapFade, setSwapFade] = useState(false);

  const filtered = useMemo(
    () => (group === 'all' ? parts : parts.filter((p) => p.group === group)),
    [parts, group]
  );

  // Folded strip state (cheolhwi.space exponential lerp + smoothstep accordion)
  const containerRef = useRef<HTMLDivElement | null>(null);
  const itemRefs = useRef<(HTMLDivElement | null)[]>([]);
  const stripStateRef = useRef({
    s: 0,
    target: 0,
    introOffset: 0,
    dragging: false,
    dragStartX: 0,
    dragLastX: 0,
    dragLastT: 0,
    dragV: 0,
    snapTimer: 0 as number | ReturnType<typeof setTimeout>,
  });

  const [activeIdx, setActiveIdx] = useState(0);
  const activePart = filtered[activeIdx] ?? null;

  // Custom "• Inspect / Download" cursor over centered active item
  const [cursorState, setCursorState] = useState({ visible: false, x: 0, y: 0, label: 'Download' });
  // Floating .peek preview for Index table
  const [peekState, setPeekState] = useState<{ part: Live2DPartMeta | null; x: number; y: number }>({
    part: null,
    x: 0,
    y: 0,
  });

  useEffect(() => {
    onActiveChange?.(activeIdx, filtered.length, activePart);
  }, [activeIdx, filtered.length, activePart, onActiveChange]);

  // Reset strip position gently when switching group
  const switchGroup = (next: string) => {
    if (next === group) return;
    setSwapFade(true);
    setTimeout(() => {
      setGroup(next);
      stripStateRef.current.s = 0;
      stripStateRef.current.target = 0;
      setActiveIdx(0);
      setSwapFade(false);
    }, 240);
  };

  // Frame-rate-independent accordion layout loop (exact cheolhwi.space math)
  useEffect(() => {
    if (subMode !== 'strip') return;
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const st = stripStateRef.current;
    st.introOffset = reduced ? 0 : Math.min(window.innerWidth * 0.25, 220);

    let rafId = 0;
    let lastT = performance.now();
    let prevActive = Math.round(st.s);

    const layout = (now: number) => {
      const dt = Math.min(48, Math.max(1, now - lastT));
      lastT = now;

      const k = reduced ? 1 : 1 - Math.pow(1 - 0.1, dt / 16.67);
      const maxIdx = Math.max(0, filtered.length - 1);
      st.target = Math.max(0, Math.min(maxIdx, st.target));
      st.s += (st.target - st.s) * k;
      if (st.introOffset > 0.2) {
        st.introOffset *= Math.pow(1 - 0.055, dt / 16.67);
      } else {
        st.introOffset = 0;
      }

      const rounded = Math.max(0, Math.min(maxIdx, Math.round(st.s)));
      if (rounded !== prevActive) {
        prevActive = rounded;
        setActiveIdx(rounded);
      }

      const vw = containerRef.current?.clientWidth || window.innerWidth;
      const vh = containerRef.current?.clientHeight || window.innerHeight;
      const centerX = vw * 0.5;
      const cardH = Math.min(vh * 0.44, 390);
      const sliver = Math.max(48, Math.min(76, vw * 0.052));
      const baseGap = 8;
      const flankGap = Math.max(36, Math.min(78, vw * 0.048));

      // Compute widths and cumulative positions
      const n = filtered.length;
      const widths = new Array<number>(n);
      const gaps = new Array<number>(n);
      for (let i = 0; i < n; i++) {
        const part = filtered[i];
        const a = smoothstep(Math.max(0, 1 - Math.abs(i - st.s)));
        const aspect = Math.max(0.55, Math.min(1.45, part.bounds.w / Math.max(1, part.bounds.h)));
        const fullW = Math.max(168, Math.min(340, cardH * aspect));
        widths[i] = sliver + (fullW - sliver) * a;
        gaps[i] = baseGap + (flankGap - baseGap) * a;
      }

      // Compute anchor offset so fractional index st.s sits dead-center on centerX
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
      const shiftX = centerX - activeCenter + st.introOffset;

      for (let i = 0; i < n; i++) {
        const el = itemRefs.current[i];
        if (!el) continue;
        const left = xs[i] + shiftX;
        const w = widths[i];
        el.style.transform = `translate3d(${left.toFixed(1)}px, 0, 0)`;
        el.style.width = `${w.toFixed(1)}px`;
        el.style.height = `${cardH.toFixed(1)}px`;
      }

      rafId = requestAnimationFrame(layout);
    };

    rafId = requestAnimationFrame(layout);
    return () => cancelAnimationFrame(rafId);
  }, [filtered, subMode]);

  // Keyboard left/right navigation
  useEffect(() => {
    if (subMode !== 'strip') return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'ArrowRight' || e.key === 'ArrowDown') {
        stripStateRef.current.target = Math.min(filtered.length - 1, Math.round(stripStateRef.current.target) + 1);
      } else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') {
        stripStateRef.current.target = Math.max(0, Math.round(stripStateRef.current.target) - 1);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [filtered.length, subMode]);

  const scheduleSnap = () => {
    clearTimeout(stripStateRef.current.snapTimer);
    stripStateRef.current.snapTimer = setTimeout(() => {
      stripStateRef.current.target = Math.round(stripStateRef.current.target);
    }, 160);
  };

  const downloadPart = (part: Live2DPartMeta) => {
    const a = document.createElement('a');
    a.href = part.src;
    a.download = `${part.id}.png`;
    a.click();
  };

  return (
    <div className="relative w-full h-full bg-paper view-enter overflow-hidden">
      {/* Top horizontal sub-nav (Group filter + Strip / Index switch) */}
      <div
        className="fixed z-30 flex items-center gap-5"
        style={{
          top: 'var(--pad)',
          left: 'calc(var(--pad) + var(--side) + 48px)',
        }}
      >
        <div className="flex items-center gap-4">
          {GROUPS.map((g) => {
            const cnt = g.id === 'all' ? parts.length : parts.filter((p) => p.group === g.id).length;
            return (
              <button
                key={g.id}
                onClick={() => switchGroup(g.id)}
                className={`ed-toggle inline-flex items-baseline gap-1.5 ${
                  group === g.id ? 'is-active' : ''
                }`}
              >
                <span>{g.label}</span>
                <span className="num text-[10px] opacity-65">{cnt}</span>
              </button>
            );
          })}
        </div>

        <span className="h-3 w-px bg-[var(--line)]" />

        <div className="flex items-center gap-3">
          <button
            onClick={() => setSubMode('strip')}
            className={`ed-toggle ${subMode === 'strip' ? 'is-active' : ''}`}
          >
            Strip
          </button>
          <button
            onClick={() => setSubMode('index')}
            className={`ed-toggle ${subMode === 'index' ? 'is-active' : ''}`}
          >
            Index
          </button>
        </div>
      </div>

      {/* STRIP MODE: Folded horizontal accordion (cheolhwi.space #index) */}
      {subMode === 'strip' && (
        <>
          <div className="center-bar" />
          <div
            ref={containerRef}
            className={`relative w-full h-full mask-rail transition-opacity duration-300 ${
              swapFade ? 'opacity-0' : 'opacity-100'
            }`}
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
              if (cursorState.visible) {
                setCursorState((c) => ({ ...c, x: e.clientX, y: e.clientY }));
              }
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
            <div className="absolute left-0 right-0 top-[21%]">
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
                      if (isActive) {
                        downloadPart(p);
                      } else {
                        stripStateRef.current.target = idx;
                      }
                    }}
                    onMouseEnter={(e) => {
                      if (isActive) {
                        setCursorState({ visible: true, x: e.clientX, y: e.clientY, label: 'Download PNG' });
                      }
                    }}
                    onMouseLeave={() => {
                      if (isActive) setCursorState((c) => ({ ...c, visible: false }));
                    }}
                    className={`absolute top-0 left-0 bg-[var(--soft)] border border-[var(--line)] overflow-hidden flex items-center justify-center p-4 transition-colors duration-300 ${
                      isActive ? 'cursor-none border-[var(--ink)]/25' : 'cursor-pointer hover:opacity-85'
                    }`}
                  >
                    <img
                      src={p.src}
                      alt={p.nameZh}
                      draggable={false}
                      className="max-w-full max-h-full object-contain pointer-events-none select-none transition-opacity duration-500"
                    />
                    <span className="absolute bottom-2 left-2.5 text-[10px] num text-[var(--grey)]">
                      {String(p.zIndex).padStart(2, '0')}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Editorial 2-column Metadata strip beneath the centered part */}
          {activePart && (
            <div
              className="fixed left-1/2 -translate-x-1/2 z-30 w-[min(520px,calc(100vw-280px))] border-t border-[var(--line)] pt-3.5 bg-paper/95"
              style={{ bottom: 'calc(var(--pad) + 36px)' }}
            >
              <div className="grid grid-cols-4 gap-x-5 gap-y-2.5">
                <div>
                  <div className="text-[var(--grey)] mb-1.5">Part</div>
                  <div className="text-[var(--ink)] font-bold truncate">{activePart.nameZh}</div>
                </div>
                <div>
                  <div className="text-[var(--grey)] mb-1.5">Identifier</div>
                  <div className="text-[var(--ink)] truncate">{activePart.id}</div>
                </div>
                <div>
                  <div className="text-[var(--grey)] mb-1.5">Format</div>
                  <div className="text-[var(--ink)] num">
                    {activePart.bounds.w} × {activePart.bounds.h} px
                  </div>
                </div>
                <div>
                  <div className="text-[var(--grey)] mb-1.5">Mesh / zIndex</div>
                  <div className="text-[var(--ink)] num">
                    {activePart.meshCols}×{activePart.meshRows} · z{String(activePart.zIndex).padStart(2, '0')}
                  </div>
                </div>
              </div>
              <div className="flex items-center justify-between mt-3.5 pt-3 border-t border-[var(--line)] text-[11px]">
                <span className="text-[var(--grey)] num">
                  Origin ({activePart.bounds.x}, {activePart.bounds.y}) · Stencil: {activePart.clipBy ?? 'None'}
                </span>
                <div className="flex items-center gap-5">
                  <button
                    onClick={() => downloadPart(activePart)}
                    className="ed-toggle text-[var(--ink)] hover:italic"
                  >
                    Download PNG
                  </button>
                  <button onClick={onBackToStage} className="ed-toggle hover:italic">
                    Stage
                  </button>
                </div>
              </div>
            </div>
          )}
        </>
      )}

      {/* INDEX MODE: 2-Column Swiss Hairline Table with floating .peek preview (cheolhwi.space #about Index) */}
      {subMode === 'index' && (
        <div
          className="w-full h-full overflow-y-auto mask-rail"
          style={{
            paddingTop: 'calc(var(--pad) + 46px)',
            paddingBottom: 'calc(var(--pad) + 24px)',
            paddingLeft: 'calc(var(--pad) + var(--side) + 48px)',
            paddingRight: 'var(--pad)',
          }}
          onMouseMove={(e) => {
            if (peekState.part) {
              setPeekState((s) => ({ ...s, x: e.clientX, y: e.clientY }));
            }
          }}
        >
          <div className="max-w-4xl">
            <div className="flex items-baseline justify-between mb-6">
              <div className="text-[var(--ink)] font-bold">
                {modelName} — Parts Index
              </div>
              <div className="text-[var(--grey)] num">{filtered.length} layers</div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 border-t border-[var(--line)]">
              {filtered.map((p, idx) => (
                <button
                  key={p.id}
                  onClick={() => downloadPart(p)}
                  onMouseEnter={(e) => setPeekState({ part: p, x: e.clientX, y: e.clientY })}
                  onMouseLeave={() => setPeekState((s) => ({ ...s, part: null }))}
                  className={`flex items-baseline justify-between py-3 px-3 border-b border-[var(--line)] text-[11px] text-[var(--grey)] hover:text-[var(--ink)] transition-colors duration-200 cursor-pointer text-left ${
                    idx % 2 === 0 ? 'md:border-r md:border-[var(--line)]' : ''
                  }`}
                >
                  <span className="flex items-baseline gap-3 min-w-0">
                    <span className="num text-[10px] w-5 shrink-0">{String(p.zIndex).padStart(2, '0')}</span>
                    <span className="text-[var(--ink)] truncate">{p.nameZh}</span>
                    <span className="truncate opacity-70">{p.id}</span>
                  </span>
                  <span className="num text-[10px] shrink-0 ml-3">
                    {p.bounds.w}×{p.bounds.h}
                  </span>
                </button>
              ))}
            </div>

            <div className="mt-8 flex items-center justify-between text-[11px] text-[var(--grey)]">
              <span>Click any row to download isolated RGBA PNG</span>
              <button onClick={onBackToStage} className="ed-toggle">
                Back to Stage
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Custom Pointer-Following Cursor ("• Download PNG") */}
      <div
        className={`ed-cursor ${cursorState.visible ? 'is-visible' : ''}`}
        style={{
          transform: `translate3d(${cursorState.x + 10}px, ${cursorState.y - 6}px, 0)`,
        }}
      >
        {cursorState.label}
      </div>

      {/* Floating Hover Preview (.peek) */}
      <div
        className={`ed-peek ${peekState.part ? 'is-visible' : ''}`}
        style={{
          transform: `translate3d(${Math.min(window.innerWidth - 180, peekState.x + 22)}px, ${Math.min(
            window.innerHeight - 180,
            Math.max(20, peekState.y - 78)
          )}px, 0)`,
        }}
      >
        {peekState.part && (
          <img
            src={peekState.part.src}
            alt={peekState.part.nameZh}
            className="max-w-full max-h-full object-contain"
          />
        )}
      </div>
    </div>
  );
}
